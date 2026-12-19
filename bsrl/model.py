"""Pre-activation ResNet with KataGo-style global pooling (b6 x c64 by default)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

PLANES, SIDE, GLOBALS = 11, 21, 5
# grid cells of the relative moves forward / left / right (row * 21 + col)
MOVE_CELLS = [9 * SIDE + 10, 10 * SIDE + 9, 10 * SIDE + 11]


class Block(nn.Module):
    def __init__(self, c, gpool=False):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(c)
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.gpool = nn.Linear(2 * c, c) if gpool else None

    def forward(self, x):
        t = self.conv1(F.relu(self.bn1(x)))
        if self.gpool is not None:
            g = torch.cat([t.mean(dim=(2, 3)), t.amax(dim=(2, 3))], dim=1)
            t = t + self.gpool(g)[:, :, None, None]
        t = self.conv2(F.relu(self.bn2(t)))
        return x + t


class Net(nn.Module):
    def __init__(self, blocks=6, channels=64, gpool_at=(2, 4)):
        super().__init__()
        c = channels
        self.cfg = dict(blocks=blocks, channels=channels, gpool_at=tuple(gpool_at))
        self.stem = nn.Conv2d(PLANES, c, 5, padding=2, bias=False)
        self.gfc = nn.Linear(GLOBALS, c)
        self.blocks = nn.ModuleList([Block(c, gpool=(i in gpool_at)) for i in range(blocks)])
        self.bn = nn.BatchNorm2d(c)
        self.p1 = nn.Conv2d(c, 32, 1)
        self.p2 = nn.Conv2d(32, 1, 1)
        self.v1 = nn.Conv2d(c, 32, 1)
        self.v2 = nn.Linear(64, 64)
        self.v3 = nn.Linear(64, 4)
        self.register_buffer("move_cells", torch.tensor(MOVE_CELLS, dtype=torch.long), persistent=False)

    def forward(self, planes, glob):
        x = self.stem(planes) + self.gfc(glob)[:, :, None, None]
        for b in self.blocks:
            x = b(x)
        x = F.relu(self.bn(x))
        p = self.p2(F.relu(self.p1(x))).flatten(1)  # [B, 441]
        logits = p.index_select(1, self.move_cells)  # [B, 3]
        v = F.relu(self.v1(x))
        v = torch.cat([v.mean(dim=(2, 3)), v.amax(dim=(2, 3))], dim=1)
        v = torch.tanh(self.v3(F.relu(self.v2(v))))
        return logits, v


def losses(model, batch, device, value_w=1.5, policy_w=1.0):
    planes, glob, pol, val, mask = [torch.from_numpy(x).to(device, non_blocking=True) for x in batch]
    planes = planes.float() * (1.0 / 64)
    logits, v = model(planes, glob)
    logits = logits.float().masked_fill(mask < 0.5, -1e4)
    logp = F.log_softmax(logits, dim=1)
    lp = -(pol * logp).sum(1).mean()
    lv = F.mse_loss(v.float(), val)
    return policy_w * lp + value_w * lv, lp.detach(), lv.detach()


def make_optimizer(model, lr=1e-3):
    return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=1e-5)


@torch.no_grad()
def evaluate(model, planes, glob, device, amp=False):
    """numpy in (planes as uint8 = value*64) -> numpy (logits [M,3], values [M,4]) out."""
    import numpy as np

    m = len(planes)
    if m == 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 4), np.float32)
    # pad to a bucket so cuDNN autotuning sees only a few shapes
    bucket = 512 if m > 64 else 16
    mp = (m + bucket - 1) // bucket * bucket
    if mp != m:
        planes = np.concatenate([planes, np.zeros((mp - m,) + planes.shape[1:], planes.dtype)])
        glob = np.concatenate([glob, np.zeros((mp - m,) + glob.shape[1:], glob.dtype)])
    p = torch.from_numpy(planes).to(device, non_blocking=True).float() * (1.0 / 64)
    g = torch.from_numpy(glob).to(device, non_blocking=True)
    if amp:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, v = model(p, g)
    else:
        l, v = model(p, g)
    return l[:m].float().cpu().numpy(), v[:m].float().cpu().numpy()


def export_onnx(model, path):
    model = model.eval()
    dev = next(model.parameters()).device
    p = torch.zeros(2, PLANES, SIDE, SIDE, device=dev)
    g = torch.zeros(2, GLOBALS, device=dev)
    torch.onnx.export(
        model,
        (p, g),
        path,
        input_names=["planes", "globals"],
        output_names=["logits", "values"],
        dynamic_axes={"planes": {0: "b"}, "globals": {0: "b"}, "logits": {0: "b"}, "values": {0: "b"}},
        opset_version=17,
        dynamo=False,
    )


BUCKETS = [16, 64, 256, 1024, 2048, 4096, 6144, 8192, 12288]


class Infer:
    """Batched inference: pads to fixed bucket sizes; on CUDA uses bf16, channels_last and torch.compile."""

    def __init__(self, model, device, compile=True, mode="max-autotune-no-cudagraphs"):
        self.model = model
        self.device = device
        self.cuda = device == "cuda"
        if self.cuda:
            model.to(memory_format=torch.channels_last)

            def f(p, g):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    l, v = model(p, g)
                return l.float(), v.float()

            import torch._dynamo as dynamo

            dynamo.config.cache_size_limit = 64
            dynamo.config.accumulated_cache_size_limit = 512
            self.fn = torch.compile(f, mode=mode, dynamic=False) if compile else f
        else:
            self.fn = model

    @torch.no_grad()
    def __call__(self, planes, glob):
        import numpy as np

        m = len(planes)
        if m == 0:
            return np.zeros((0, 3), np.float32), np.zeros((0, 4), np.float32)
        mp = next((b for b in BUCKETS if b >= m), (m + 4095) // 4096 * 4096)
        if mp != m:
            planes = np.concatenate([planes, np.zeros((mp - m,) + planes.shape[1:], planes.dtype)])
            glob = np.concatenate([glob, np.zeros((mp - m,) + glob.shape[1:], glob.dtype)])
        p = torch.from_numpy(planes).to(self.device, non_blocking=True).float() * (1.0 / 64)
        g = torch.from_numpy(glob).to(self.device, non_blocking=True)
        if self.cuda:
            p = p.contiguous(memory_format=torch.channels_last)
        was = self.model.training
        self.model.eval()
        l, v = self.fn(p, g)
        if was:
            self.model.train()
        return l[:m].cpu().numpy(), v[:m].cpu().numpy()
