"""SO101 pick and place: Isaac Lab training and real-robot deployment in a single file.

    python3 so101_rl.py assets             # 0. download the arm model, build the box, tray and desk
    python3 so101_rl.py teacher            # 1. train the action network with PPO (privileged critic)
    python3 so101_rl.py student            # 2. train the vision network in simulation, labeled automatically
    python3 so101_rl.py play               # watch the policy in Isaac Sim (--teacher: ground-truth poses)
    python3 so101_rl.py eval               # measure the success rate in simulation
    python3 so101_rl.py check              # measure pose error on recorded real images
    python3 so101_rl.py real               # 3. run on the real arm (--sim: fake arm, real cameras)

Frame: base_link, x forward, y left, z up, meters. Control rate: 15 Hz.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# Python of the two conda environments; override with environment variables
SIM_PY = Path(os.environ.get("SO101_SIM_PY", Path.home() / "anaconda3/envs/env_isaaclab/bin/python"))
REAL_PY = Path(os.environ.get("SO101_REAL_PY", Path.home() / "anaconda3/envs/lerobot/bin/python"))
if __name__ == "__main__":
    want = REAL_PY if len(sys.argv) > 1 and sys.argv[1] == "real" else SIM_PY
    if Path(sys.prefix).resolve() != want.parents[1].resolve():
        os.execv(want, [str(want), str(Path(__file__).resolve()), *sys.argv[1:]])

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
ASSETS, RUNS = ROOT / "assets", ROOT / "runs"
CAL = json.loads((ROOT / "real2sim.json").read_text())
DEV = json.loads((ROOT / "devices.json").read_text())     # arm port and cameras: the only file to edit on a new machine

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
HZ = 15                                                 # policy rate
STEP = torch.tensor([0.045, 0.045, 0.045, 0.052, 0.065, 0.12])   # max change of the joint target per step (rad)
TABLE_Z = -0.005
BOX = (0.064, 0.036, 0.031)                             # box length x width x height (measured)
HOLD = 0.29                                             # gripper angle when holding the rigid simulated box
TRAY, TRAY_H, WALL = 0.080, 0.026, 0.0020               # tray outer side, height, wall thickness (collision; inner 76 x 76 x 26 mm, measured)
TRAY_SEE, TRAY_SEE_H = 0.073, 0.024                     # visible tray size, measured from real images
ROLL_FIX = -math.radians(2.789)                         # wrist-roll zero offset between the official USD and URDF
GRIP0, GRIP_SPAN = math.radians(-10.0), math.radians(127.912)   # gripper angle at 0 %, and travel from 0 to 100 %
HOME = torch.tensor([math.radians(v) for v in (4.7, -99.0, 87.5, 62.2, -0.7)] + [GRIP0 + 0.01 * GRIP_SPAN])      # start pose of the recorded demonstrations, in model angles
TIP = (-0.0079, -0.0002, -0.0981)                       # inner tip of the fixed jaw, in the gripper frame
GRASP = 0.0185                                          # distance from the box center to the fixed jaw while held


class Guard:
    """Action-order guard (shared by sim and real). Lift straight up before turning the base; lower before opening; hold still while the gripper opens about 1 cm wider than the box, otherwise the jaws drag it onto the tray wall. Uses only joint targets and tip height."""
    UP, DOWN, WIDE, SHUT = 0.042, 0.030, GRIP0 + 0.36 * GRIP_SPAN, GRIP0 + 0.31 * GRIP_SPAN
    OPEN, STILL = GRIP0 + 0.29 * GRIP_SPAN, True

    def __init__(self, n=1, device="cpu"):
        self.state, self.count = torch.zeros(n, dtype=torch.long, device=device), torch.zeros(n, device=device)      # 0 free, 1 grasping, 2 carrying, 3 may release, 4 releasing
        self.opened, self.low = torch.zeros(n, dtype=torch.bool, device=device), torch.full((n,), 0.004, device=device)      # low: lowest tip height seen during the grasp

    def reset(self, ids=slice(None), state=0, opened=False):
        self.state[ids], self.count[ids], self.opened[ids], self.low[ids] = state, 0, opened, 0.004

    def __call__(self, prev, target, z):
        """prev, target: previous and current joint targets (n,6); z: tip height (n,). Returns the corrected target."""
        s, g, target = self.state, target[:, 5], target.clone()
        self.opened |= g > self.WIDE
        new = torch.where((s == 0) & self.opened & (g < self.SHUT) & (z < 0.030), 1, s)
        self.low = torch.where((s == 0) & (new == 1), z, torch.where(s == 1, torch.minimum(self.low, z), self.low)).clamp(0, 0.025).to(self.low.dtype)
        new = torch.where((s == 1) & (z > self.low + self.UP), 2, new)
        new = torch.where((s == 2) & (z < self.low + self.DOWN), 3, new)
        opening = (s == 2) & (g > prev[:, 5] + 0.01)
        self.count = torch.where((s == 1) & (new == 1) | opening & (new == 2), self.count + 1, torch.where(s == 1, 0, (self.count - 1).clamp(0)))
        new = torch.where((s == 1) & (g > self.WIDE) | (new == 1) & (self.count > 3 * HZ) | (new == 2) & (self.count > 2 * HZ) | (s == 3) & (g > self.WIDE), 0, new)      # regrasp, or stuck for too long: let go of the constraint
        if self.STILL:
            new = torch.where((s == 3) & (g > prev[:, 5] + 0.01), 4, new)
            self.count = torch.where((s == 4) & (prev[:, 5] >= self.OPEN - 0.01), self.count + 2, self.count)         # +2 because the line above subtracts 1 every step
            new = torch.where((s == 4) & (self.count >= 3), 0, new)
        done = new != s
        self.count[done] = 0
        self.opened &= ~(done & (new != 1) & (new != 0))
        self.state = new
        target[:, 0] = torch.where(new == 1, prev[:, 0], target[:, 0])
        target[:, 5] = torch.where(new == 2, torch.minimum(target[:, 5], prev[:, 5]), target[:, 5])
        still = new == 4
        target[:, :5] = torch.where(still[:, None], prev[:, :5], target[:, :5])
        target[:, 5] = torch.where(still, torch.minimum(prev[:, 5] + 0.08, torch.full_like(g, self.OPEN)), target[:, 5])
        return target


class Floor:
    """Keeps the jaws off the desk (shared by sim and real) using the true lowest point of both jaws. Commands never go below CMD; the arm sags 4-7 mm under its own weight, so the sag is measured live and compensated to keep the real height above REAL."""
    CMD, REAL = 0.008, 0.006

    def __init__(self, device="cpu", dtype=torch.float32):
        t = lambda v: torch.tensor(v, device=device, dtype=dtype)
        J = json.loads((ASSETS / "jaws.json").read_text())
        self.chain, self.jaw = [t(T) for T in json.loads((ASSETS / "chain.json").read_text())], t(J["joint"])
        self.pts = [torch.cat([t(J[k]), torch.ones(len(J[k]), 1, device=device, dtype=dtype)], 1) for k in ("fixed", "moving")]

    def low(self, q):
        """(n,6) joint angles -> height of the lowest jaw point above the desk (n,)"""
        T = None
        for k, M in enumerate([*self.chain, self.jaw]):
            c, s = torch.cos(q[:, k]), torch.sin(q[:, k])
            T = M.expand(len(q), 4, 4) if T is None else T @ M
            if k == 5:
                fixed = F
            T = torch.stack([T[..., 0] * c[:, None] + T[..., 1] * s[:, None], T[..., 1] * c[:, None] - T[..., 0] * s[:, None], T[..., 2], T[..., 3]], -1)
            F = T
        return torch.minimum((fixed[:, 2] @ self.pts[0].T).amin(-1), (T[:, 2] @ self.pts[1].T).amin(-1)) - TABLE_Z

    def __call__(self, prev, target, q):
        """When too low, raise with the shoulder only and leave the horizontal motion alone. Returns the corrected target."""
        h, up = self.low(target), target.clone()
        sag = (self.low(prev) - self.low(q)).clamp(0, 0.012)
        need = (torch.clamp(self.REAL + sag, min=self.CMD) - h).clamp(0, 0.030)
        up[:, 1] -= 0.02
        gain = ((self.low(up) - h) / 0.02).clamp(min=0.10)
        out = target.clone()
        out[:, 1] = target[:, 1] - (need / gain).clamp(max=0.15)
        return out


LIMIT_LO = np.array([-1.9099, -1.7353, -1.6800, -1.6481, -2.7338, -0.1645])     # joint limits (rad, 0.01 margin)
LIMIT_HI = np.array([1.9099, 1.7353, 1.6800, 1.6481, 2.8312, 1.7353])
GRIP_NM = 1.2                                           # max gripper torque; LeRobot limits the real one to less than half
FRICTION = (0.347, 0.345, 0.411, 0.248, 0.222, 0.083)   # joint friction from the official system identification (N m)
LAMP, LAMP_I = (-0.12, 0.36, 0.75), 190000.0              # lamp above the desk
IMG_W, IMG_H = 160, 120


# ==================== scene assets ====================
def build_robot():
    """Download the SO101 (with the WowRobo wrist camera) from the official NVIDIA Isaac assets, flatten it into one file and recolor it: orange parts, black motors."""
    from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, retrieve_file_path
    from pxr import Gf, Sdf, Usd
    st = Usd.Stage.Open(retrieve_file_path(f"{ISAAC_NUCLEUS_DIR}/Robots_Multiphysics/RobotStudio/so101_new_calib_SysID/so101_new_calib.usda"))
    for k, v in (("Robot", "robot"), ("Sensor", "sensors"), ("Physics", "physx")):
        st.GetDefaultPrim().GetVariantSets().GetVariantSet(k).SetVariantSelection(v)
    layer = st.Flatten()
    flat = Usd.Stage.Open(layer)
    orange = Gf.Vec3f(0.93, 0.135, 0.008)
    for name, color, rough in (("material_a_d_printed", orange, 0.42), ("material_a_3d_printed", orange, 0.42),
                               ("material_sts3215", Gf.Vec3f(0.018, 0.018, 0.02), 0.45)):
        spec = flat.GetPrimAtPath(f"/so101_new_calib/Looks/{name}/Shader").GetPrimStack()[0]
        layer.GetAttributeAtPath(spec.path.AppendProperty("inputs:diffuse_color_constant")).default = color
        key = "inputs:reflection_roughness_constant"
        a = layer.GetAttributeAtPath(spec.path.AppendProperty(key)) or Sdf.AttributeSpec(spec, key, Sdf.ValueTypeNames.Float)
        a.default = rough
    layer.Export(str(ASSETS / "so101_orange.usdc"))


def build_assets():
    """Build the box, tray and desk USD files; also downloads the arm model if it is missing."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    if not (ASSETS / "so101_orange.usdc").exists():
        build_robot()

    def new(name, dynamic, mass=0.05):
        st = Usd.Stage.CreateNew(str(ASSETS / f"{name}.usda"))
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        root = UsdGeom.Xform.Define(st, f"/{name}")
        st.SetDefaultPrim(root.GetPrim())
        if dynamic:
            UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
            UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(mass)
        return st, f"/{name}"

    def material(st, root, name, color, rough=0.6, tex=None):
        m = UsdShade.Material.Define(st, f"{root}/Looks/{name}")
        s = UsdShade.Shader.Define(st, f"{root}/Looks/{name}/surface")
        s.CreateIdAttr("UsdPreviewSurface")
        s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        d = s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        if tex:
            r = UsdShade.Shader.Define(st, f"{root}/Looks/{name}/st")
            r.CreateIdAttr("UsdPrimvarReader_float2")
            r.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            t = UsdShade.Shader.Define(st, f"{root}/Looks/{name}/tex")
            t.CreateIdAttr("UsdUVTexture")
            t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex)
            for k in ("wrapS", "wrapT"):
                t.CreateInput(k, Sdf.ValueTypeNames.Token).Set("mirror")
            t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                r.CreateOutput("result", Sdf.ValueTypeNames.Float2))
            d.ConnectToSource(t.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        else:
            d.Set(Gf.Vec3f(*color))
        m.CreateSurfaceOutput().ConnectToSource(s.CreateOutput("surface", Sdf.ValueTypeNames.Token))
        return m

    def friction(st, root, mu):
        m = UsdShade.Material.Define(st, f"{root}/Looks/physics")
        a = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
        a.CreateStaticFrictionAttr(mu)
        a.CreateDynamicFrictionAttr(mu)
        UsdShade.MaterialBindingAPI.Apply(st.GetDefaultPrim()).Bind(m, UsdShade.Tokens.weakerThanDescendants, "physics")

    def cube(st, path, size, pos, mat, collide=True):
        c = UsdGeom.Cube.Define(st, path)
        c.CreateSizeAttr(1.0)
        c.AddTranslateOp().Set(Gf.Vec3d(*pos))
        c.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat)
        if collide:
            UsdPhysics.CollisionAPI.Apply(c.GetPrim())

    def quad(st, path, pts, mat):
        """Textured quad; pts map to the top-left, top-right, bottom-right and bottom-left of the texture"""
        m = UsdGeom.Mesh.Define(st, path)
        m.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
        m.CreateFaceVertexCountsAttr([4])
        m.CreateFaceVertexIndicesAttr([0, 3, 2, 1])
        m.CreateDoubleSidedAttr(True)
        m.CreateSubdivisionSchemeAttr("none")
        UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            [Gf.Vec2f(*v) for v in ((0, 1), (1, 1), (1, 0), (0, 0))])
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)

    # box: texture taken from real wrist-camera images; label up, flap at the +x end
    st, r = new("box", True, 0.045)
    friction(st, r, 0.5)
    tex = {k: material(st, r, k, None, 0.55, f"box_{k}.png") for k in ("top", "side", "back", "end")}
    x, y, z = (v / 2 for v in BOX)
    cube(st, f"{r}/body", BOX, (0, 0, 0), tex["back"])
    e = 0.0002                                          # texture sits slightly above the box surface
    quad(st, f"{r}/top", ((x, y, z + e), (x, -y, z + e), (-x, -y, z + e), (-x, y, z + e)), tex["top"])
    quad(st, f"{r}/bottom", ((x, -y, -z - e), (x, y, -z - e), (-x, y, -z - e), (-x, -y, -z - e)), tex["back"])
    quad(st, f"{r}/sideA", ((-x, -y - e, z), (x, -y - e, z), (x, -y - e, -z), (-x, -y - e, -z)), tex["back"])
    quad(st, f"{r}/sideB", ((x, y + e, z), (-x, y + e, z), (-x, y + e, -z), (x, y + e, -z)), tex["side"])
    quad(st, f"{r}/endA", ((x + e, -y, z), (x + e, y, z), (x + e, y, -z), (x + e, -y, -z)), tex["end"])
    quad(st, f"{r}/endB", ((-x - e, y, z), (-x - e, -y, z), (-x - e, -y, -z), (-x - e, y, -z)), tex["back"])
    cube(st, f"{r}/flap", (0.0012, BOX[1] + 0.0016, 0.0016), (x + 0.0004, 0, z - 0.0002), tex["back"], False)     # paper edge sticking out at the flap
    st.Save()

    # tray: light-blue cardboard box with a white paper bottom
    st, r = new("tray", True, 0.06)
    friction(st, r, 0.5)
    teal, inner = material(st, r, "teal", (0.42, 0.74, 0.73), 0.6), material(st, r, "inner", (0.86, 0.87, 0.90), 0.5)
    w = 0.0015
    cube(st, f"{r}/bottom", (TRAY_SEE, TRAY_SEE, WALL), (0, 0, WALL / 2), teal)
    cube(st, f"{r}/paper", (TRAY_SEE - 2 * w, TRAY_SEE - 2 * w, 0.0004), (0, 0, WALL + 0.0002), inner, False)
    for i, (dx, dy) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        e, size = (TRAY_SEE - w) / 2, (w, TRAY_SEE, TRAY_SEE_H) if dx else (TRAY_SEE, w, TRAY_SEE_H)
        cube(st, f"{r}/wall{i}", size, (dx * e, dy * e, TRAY_SEE_H / 2), teal, False)
        e, size = (TRAY - WALL) / 2, (WALL, TRAY, TRAY_H) if dx else (TRAY, WALL, TRAY_H)
        cube(st, f"{r}/stop{i}", size, (dx * e, dy * e, TRAY_H / 2), teal)          # invisible collision walls
        UsdGeom.Imageable(st.GetPrimAtPath(f"{r}/stop{i}")).MakeInvisible()
    st.Save()

    # desk: left edge at y=-0.145, front edge at x=0.50 (measured from wrist images); light gray floor outside
    st, r = new("desk", False)
    friction(st, r, 0.35)
    wood, floor = material(st, r, "wood", None, 0.42, "wood.png"), material(st, r, "floor", (0.74, 0.80, 0.80), 0.8)
    x0, x1, y0, y1 = -0.45, 0.50, -0.145, 0.80
    cube(st, f"{r}/slab", (x1 - x0, y1 - y0, 0.03), ((x0 + x1) / 2, (y0 + y1) / 2, TABLE_Z - 0.0155), wood)
    quad(st, f"{r}/top", ((x0, y0, TABLE_Z), (x0, y1, TABLE_Z), (x1, y1, TABLE_Z), (x1, y0, TABLE_Z)), wood)
    cube(st, f"{r}/ground", (2.4, 2.4, 0.01), (0.1, 0.1, -0.75), floor, False)
    st.Save()


# ==================== vision network (shared by sim and real) ====================
# The action is added to the previous command (-1..1 times STEP). Adding to the measured angle instead would stall below joint friction.
class Eye(torch.nn.Module):
    """Encoder for one camera: first three stages of an ImageNet ResNet18 plus spatial soft-argmax keypoints"""

    def __init__(self, pretrained):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18
        from torchvision.ops import FrozenBatchNorm2d
        n = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None, norm_layer=FrozenBatchNorm2d)
        n.layer3[0].conv1.stride = n.layer3[0].downsample[0].stride = (1, 1)        # keep a higher resolution for better localization
        self.net = torch.nn.Sequential(n.conv1, n.bn1, n.relu, n.maxpool, n.layer1, n.layer2, n.layer3)
        self.head = torch.nn.Conv2d(256, 96, 1)

    def forward(self, x):
        h = self.head(self.net(x.contiguous(memory_format=torch.channels_last)))
        p = h.flatten(2).softmax(-1).view_as(h)
        gy = torch.linspace(-1, 1, h.shape[2], device=h.device)
        gx = torch.linspace(-1, 1, h.shape[3], device=h.device)
        return torch.cat([(p.sum(2) * gx).sum(-1), (p.sum(3) * gy).sum(-1), h.amax((2, 3)) * 0.1], 1)


class Student(torch.nn.Module):
    """Inputs: front image, wrist image (uint8 or 0-1) and six joint angles (rad). Nothing else."""

    def __init__(self, pretrained=False):
        super().__init__()
        self.front, self.wrist = Eye(pretrained), Eye(pretrained)
        L = torch.nn.Linear
        self.trunk = torch.nn.Sequential(L(96 * 6 + 6, 512), torch.nn.ReLU(), L(512, 512), torch.nn.ReLU(), L(512, 256), torch.nn.ReLU())
        self.act = L(256, 6)
        self.aux = L(256, 11)           # box xyz, yaw; tray xy, yaw; held; placed
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        self.register_buffer("q0", torch.tensor([0.0, -0.4, 0.4, 1.0, 0.0, 0.3]))

    def prep(self, x):
        x = x.permute(0, 3, 1, 2).float() / 255 if x.dtype == torch.uint8 else x
        return (x - self.mean) / self.std

    def forward(self, front, wrist, q):
        z = self.trunk(torch.cat([self.front(self.prep(front)), self.wrist(self.prep(wrist)), q - self.q0], 1))
        return self.act(z), self.aux(z)


# ==================== environment ====================
def rot_xyzw(q):
    """Quaternion (x, y, z, w) -> rotation matrix"""
    x, y, z, w = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def yaw_quat(a):
    z = torch.zeros_like(a)
    return torch.stack([z, z, torch.sin(a / 2), torch.cos(a / 2)], -1)


def quat_from_mat(R):
    from isaaclab.utils.math import quat_from_matrix
    return quat_from_matrix(R)


def env_cfg(num_envs, cameras=False, device="cuda:0", seed=0, show=None):
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.envs import DirectRLEnvCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab.sim import SimulationCfg
    from isaaclab.utils import configclass
    from isaaclab.visualizers import VisualizerCfg
    from isaaclab_physx.physics import PhysxCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

    if not all((ASSETS / k).exists() for k in ("box.usda", "tray.usda", "desk.usda", "so101_orange.usdc")):
        import subprocess               # separate process: USD must not be loaded before Isaac Sim starts
        subprocess.run([sys.executable, __file__, "assets"], check=True)
    body = PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=1.0,
                             solver_position_iteration_count=16, solver_velocity_iteration_count=1)
    q90 = math.sqrt(0.5)

    def intr(fx, fy, cx, cy):
        s = IMG_W / 640
        return sim_utils.PinholeCameraCfg.from_intrinsic_matrix(
            [fx * s, 0, cx * s, 0, fy * s, cy * s, 0, 0, 1], IMG_W, IMG_H, clipping_range=(0.01, 2.5))

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        desk = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Desk", spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS / "desk.usda")))
        robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(ASSETS / "so101_orange.usdc"),
                rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=1.0),
                articulation_props=PhysxArticulationCfg(enabled_self_collisions=False, solver_position_iteration_count=16,
                                                        solver_velocity_iteration_count=1)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.01576, -0.02079, -0.03248), rot=(0.0, 0.0, q90, q90),
                                                       joint_pos=dict(zip(JOINTS, HOME.tolist()))),
            actuators={"servo": ImplicitActuatorCfg(
                joint_names_expr=[".*"], stiffness=None, damping=None,      # stiffness and damping from the system identification in the official USD
                effort_limit_sim={JOINTS[-1]: GRIP_NM, "(shoulder|elbow|wrist).*": 3.35},
                armature=dict(zip(JOINTS, (0.0676, 0.0276, 0.0377, 0.0507, 0.0549, 0.0776))),
                friction=dict(zip(JOINTS, FRICTION)), dynamic_friction=dict(zip(JOINTS, FRICTION)))},
            soft_joint_pos_limit_factor=1.0)
        box = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Box",
            spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS / "box.usda"), rigid_props=body),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.24, 0.06, 0.02)))
        tray = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Tray",
            spawn=sim_utils.UsdFileCfg(usd_path=str(ASSETS / "tray.usda"), rigid_props=body),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.245, -0.055, 0.0)))
        dome = AssetBaseCfg(prim_path="/World/Dome", spawn=sim_utils.DomeLightCfg(intensity=420.0, color=(0.95, 0.98, 1.0)))
        lamp = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Lamp", init_state=AssetBaseCfg.InitialStateCfg(pos=LAMP),
                            spawn=sim_utils.SphereLightCfg(intensity=LAMP_I, radius=0.05, color=(1.0, 0.98, 0.95)))

    scene = SceneCfg(num_envs=num_envs, env_spacing=3.0, replicate_physics=True)
    if cameras:
        rtx = IsaacRtxRendererCfg()
        f = CAL["front"]
        Rf = torch.tensor(f["R"], dtype=torch.float32)
        scene.front = CameraCfg(
            prim_path="{ENV_REGEX_NS}/FrontCam", width=IMG_W, height=IMG_H, data_types=["rgb"],
            spawn=intr(f["f"], f["f"], *f["c"]), renderer_cfg=rtx, update_latest_camera_pose=True,
            offset=CameraCfg.OffsetCfg(pos=tuple(f["pos"]), rot=tuple(quat_from_mat(Rf).tolist()), convention="ros"))
        w = CAL["wrist"]                                # official WowRobo wrist-camera pose, corrected with real images (about 3 deg, 5 mm)
        scene.wrist = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/gripper/WristCam", width=IMG_W, height=IMG_H, data_types=["rgb"],
            spawn=intr(339.266, 338.82, 323.558, 250.274), renderer_cfg=rtx, update_latest_camera_pose=True,
            offset=CameraCfg.OffsetCfg(pos=tuple(w["pos"]), rot=tuple(w["quat_xyzw_opengl"]), convention="opengl"))

    if show:                                            # spectator view for videos
        from isaaclab.utils.math import create_rotation_matrix_from_view
        eye, at = torch.tensor([[0.62, -0.42, 0.40]]), torch.tensor([[0.17, 0.02, 0.05]])
        q = quat_from_mat(create_rotation_matrix_from_view(eye, at, "Z"))[0]
        scene.show = CameraCfg(
            prim_path="{ENV_REGEX_NS}/ShowCam", width=show[0], height=show[1], data_types=["rgb"], renderer_cfg=IsaacRtxRendererCfg(),
            spawn=sim_utils.PinholeCameraCfg(focal_length=20.0, clipping_range=(0.02, 5.0)),
            offset=CameraCfg.OffsetCfg(pos=tuple(eye[0].tolist()), rot=tuple(q.tolist()), convention="opengl"))

    @configclass
    class Cfg(DirectRLEnvCfg):
        decimation = 8
        episode_length_s = 14.0
        action_space = 6
        observation_space = 48
        state_space = 0
        sim = SimulationCfg(dt=1 / (HZ * 8), render_interval=8, device=device,
                            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0), physics=PhysxCfg(
            bounce_threshold_velocity=0.2, gpu_max_rigid_patch_count=2 ** 19, gpu_found_lost_pairs_capacity=2 ** 22,
            gpu_total_aggregate_pairs_capacity=2 ** 22, gpu_collision_stack_size=2 ** 27))
        hard: bool = True

    c = Cfg(scene=scene, seed=seed)
    c.sim.default_visualizer_cfg = VisualizerCfg(eye=(0.75, -0.45, 0.5), lookat=(0.2, 0.0, 0.05))
    return c


def env_class():
    from isaaclab.envs import DirectRLEnv

    class PickPlaceEnv(DirectRLEnv):
        def __init__(self, cfg, render_mode=None, **kw):
            super().__init__(cfg, render_mode, **kw)
            d, n = self.device, self.num_envs
            self.robot, self.box, self.tray = self.scene["robot"], self.scene["box"], self.scene["tray"]
            self.jid = torch.tensor(self.robot.find_joints(JOINTS, preserve_order=True)[0], device=d)
            self.gid = self.robot.find_bodies("gripper")[0][0]
            self.mid = self.robot.find_bodies("moving_jaw_so101_v1")[0][0]
            lim = self.robot.data.soft_joint_pos_limits.torch[0, self.jid]
            self.lo, self.hi = lim[:, 0] + 0.01, lim[:, 1] - 0.01
            self.step_max, self.home, self.tip_l = STEP.to(d), HOME.to(d), torch.tensor(TIP, device=d)
            self.target = self.home.repeat(n, 1)
            self.prev_target, self.act = self.target.clone(), torch.zeros(n, 6, device=d)
            self.prev_act = self.act.clone()
            self.bank = torch.tensor(np.load(ASSETS / "layouts.npz")["bank"], device=d)
            self.guard, self.floor, self.tip = Guard(n, d), Floor(d), torch.ones(n, 3, device=d)
            self.eyes, self.pace = None, torch.ones(n, 1, device=d)
            self.easy = 0.6                     # fraction of episodes that start mid-task (faster exploration; 0 during evaluation)
            self.jit = torch.zeros(n, 6, device=d)
            self.kp0 = self.robot.data.joint_stiffness.torch[:, self.jid].clone()
            self.kd0 = self.robot.data.joint_damping.torch[:, self.jid].clone()
            self.sub, self.lag, self.prev2 = 0, torch.zeros(n, device=d), self.target.clone()
            self.box.set_masses_index(masses=torch.rand(n, 1, device=d) * 0.06 + 0.025)
            self.stats = {k: torch.zeros(n, device=d) for k in ("lifted", "placed", "gentle", "clear", "success")}
            self.rel_h, self.rel_v, self.cross = torch.zeros(n, device=d), torch.zeros(n, device=d), torch.zeros(n, dtype=torch.bool, device=d)
            self.was_near, self.gp0, self.h0, self.v0, self.firm, self.dragged = self.cross.clone(), torch.zeros(n, 3, device=d), torch.zeros(n, device=d), torch.zeros(n, device=d), torch.zeros(n, device=d), torch.zeros(n, device=d)
            self.tray0 = torch.zeros(n, 3, device=d)

        # ---------- actions ----------
        def _pre_physics_step(self, actions):
            self.prev_act, self.act, self.over = self.act, actions.clamp(-1, 1), (actions.abs() - 1).clamp(0, 4)
            self.prev2, self.prev_target = self.prev_target, self.target
            self.target = self.guard(self.target, (self.target + self.act * self.step_max * self.pace).clamp(self.lo, self.hi), self.tip[:, 2])
            # keep the target close to the measured angle (not the gripper: it cannot close on an object)
            q = self.robot.data.joint_pos.torch[:, self.jid]
            self.target = self.floor(self.prev_target, self.target, q).clamp(self.lo, self.hi)
            self.target[:, :5] = torch.maximum(torch.minimum(self.target[:, :5], q[:, :5] + 0.35), q[:, :5] - 0.35)
            self.sub = 0

        def _apply_action(self):
            self.sub += 1                       # interpolate within a step, as on the real arm; lag models communication and compute delay
            s = (self.sub - self.lag)[:, None] / self.cfg.decimation
            t = torch.where(s > 0, self.prev_target + (self.target - self.prev_target) * s.clamp(0, 1),
                            self.prev2 + (self.prev_target - self.prev2) * (s + 1).clamp(0, 1))
            self.robot.set_joint_position_target_index(target=t, joint_ids=self.jid)

        # ---------- state ----------
        def _compute(self):
            o = self.scene.env_origins
            self.q = self.robot.data.joint_pos.torch[:, self.jid]
            self.qd = self.robot.data.joint_vel.torch[:, self.jid]
            pose = self.robot.data.body_link_pose_w.torch
            g = pose[:, self.gid]
            self.Rg = rot_xyzw(g[:, 3:7])
            self.tip = g[:, :3] - o + (self.Rg @ self.tip_l)
            self.open_dir, self.down = self.Rg[:, :, 0], -self.Rg[:, :, 2]
            b, t = self.box.data.root_link_pose_w.torch, self.tray.data.root_link_pose_w.torch
            self.bp, self.Rb = b[:, :3] - o, rot_xyzw(b[:, 3:7])
            self.tp, self.Rt = t[:, :3] - o, rot_xyzw(t[:, 3:7])
            self.grasp_pt = self.tip + GRASP * self.open_dir
            self.d = (self.grasp_pt - self.bp - torch.tensor([0, 0, 0.001], device=self.device)).norm(dim=-1)        # grasp at mid-height, jaw tips about 8 mm above the desk
            self.jaw = self.floor.low(self.q)
            # jaw opening must be parallel to the short side of the box (180 deg symmetric)
            ax = self.Rb[:, :2, 1] / self.Rb[:, :2, 1].norm(dim=-1, keepdim=True).clamp(min=1e-4)
            od = self.open_dir[:, :2] / self.open_dir[:, :2].norm(dim=-1, keepdim=True).clamp(min=1e-4)
            c, s = (ax * od).sum(-1), ax[:, 0] * od[:, 1] - ax[:, 1] * od[:, 0]
            self.al = torch.stack([c * c - s * s, 2 * s * c], -1)       # cos2θ, sin2θ
            rel = (self.Rt.transpose(1, 2) @ (self.bp - self.tp)[..., None])[..., 0]
            low = torch.min((self.Rb.abs() @ (torch.tensor(BOX, device=self.device) / 2))[:, 2], torch.full((self.num_envs,), 0.05, device=self.device))
            self.height = self.bp[:, 2] - low - TABLE_Z                  # lowest point of the box above the desk
            self.lifted = (self.height > 0.02) & (self.d < 0.035)
            inside = (rel[:, :2].abs() < TRAY / 2 - 0.010).all(-1) & (self.height < 0.028)
            self.inside = inside
            self.placed = inside & (self.q[:, 5] > 0.40) & (self.d > 0.018)
            flat = (self.Rb[:, 2].abs().max(-1).values > 0.94) & (self.height < 0.008)      # lying on the tray bottom, not leaning on the wall
            self.placed &= flat
            self.was_placed = inside & flat & (self.d > 0.04) | self.placed      # box inside the tray and the hand has moved away
            self.home_err = (self.q[:, :5] - self.home[:5]).abs().max(-1).values
            self.rel = rel

        def _get_observations(self):
            self._compute()
            t4 = torch.atan2(self.Rt[:, 1, 0], self.Rt[:, 0, 0]) * 4
            obs = torch.cat([self.q, self.target - self.q, self.qd * 0.1, self.tip * 5, self.open_dir, self.down,
                             (self.bp - self.grasp_pt) * 10, self.al, self.Rb[:, 2], (self.tp - self.bp) * 5,
                             torch.sin(t4)[:, None], torch.cos(t4)[:, None], self.act,
                             self.lifted[:, None].float(), self.was_placed[:, None].float()], -1)
            obs = obs.clamp(-10, 10)
            return {"policy": self._through_eyes() if self.eyes else obs, "critic": obs}

        def use_eyes(self, err=1.0):
            """Feed the action network noisy estimates from the same tracker as on the real arm, with the measured error of the vision network"""
            n, d, self.err = self.num_envs, self.device, err
            self.eyes, self.fresh, self.began = Tracker(n, d), torch.ones(n, dtype=torch.bool, device=d), torch.zeros(n, dtype=torch.bool, device=d)
            self.qb, self.ab, self.sg = torch.zeros(n, 6, device=d), torch.zeros(n, 11, device=d), torch.zeros(n, device=d)

        def _through_eyes(self):
            m, d = self.fresh, self.device
            k = int(m.sum())
            if k:
                self.qb[m] = torch.randn(k, 6, device=d) * torch.tensor([0.015 * self.err] * 5 + [0.04], device=d)
                self.ab[m] = self.err * torch.randn(k, 11, device=d) * torch.tensor([0.04, 0.04, 0.03, 0.12, 0.12, 0.03, 0.03, 0.12, 0.12, 0, 0], device=d)
                self.sg[m] = torch.rand(k, device=d) * 0.20
                self.eyes.reset(m)
            q = self.q + self.qb
            q[:, 5] = soft_grip(self, q, self.sg)
            aux = self.truth() + self.ab + torch.randn(self.num_envs, 11, device=d) * torch.tensor([0.03, 0.03, 0.03, 0.08, 0.08, 0.02, 0.02, 0.08, 0.08, 0.1, 0.1], device=d)
            h = m & self.began
            if h.any():                                 # episode starts with the box in hand: tell the tracker
                R, tip = self.eyes.fk(q)
                self.eyes.rp[h] = (R.transpose(1, 2) @ (self.bp - self.tip)[..., None])[..., 0][h]
                self.eyes.rR[h] = (R.transpose(1, 2) @ self.Rb)[h]
                self.eyes.held[h] = True
            self.fresh[:] = False
            return self.eyes(aux, q, self.target, self.act)

        # ---------- rewards ----------
        def _get_rewards(self):
            self._compute()
            # Release in mid-air: latch height and speed at the moment the box slips (not overwritten after it lands; cleared by a firm regrasp)
            gp, v = (self.Rg.transpose(1, 2) @ (self.bp - self.grasp_pt)[..., None])[..., 0], self.box.data.root_link_vel_w.torch[:, :2].norm(dim=-1)
            slide = (gp - self.gp0).norm(dim=-1)
            self.cross = self.was_near & (slide > 0.004) & (self.h0 > 0.008)
            self.rel_h = torch.where(self.cross, torch.maximum(self.rel_h, self.h0), self.rel_h)
            self.rel_v = torch.where(self.cross, torch.maximum(self.rel_v, self.v0), self.rel_v)
            self.was_near = self.d < 0.035
            self.firm = torch.where(self.was_near & (self.height > 0.02) & (slide < 0.0015), self.firm + 1, 0)
            self.rel_h[self.firm >= 5] = self.rel_v[self.firm >= 5] = 0
            self.gp0, self.h0, self.v0 = gp, self.height.clone(), v
            reach = 0.5 * (1 - torch.tanh(self.d / 0.08)) + 0.5 * torch.exp(-(self.d / 0.02) ** 2)
            pose = 0.5 * (1 + self.al[:, 0]) * self.down[:, 2].neg().clamp(0, 1)
            opened = ((self.q[:, 5] - 0.1) / 0.6).clamp(0, 1)
            lift = (self.height / 0.06).clamp(0, 1) * (self.d < 0.035)
            dxy = (self.bp - self.tp)[:, :2].norm(dim=-1)
            carry = self.lifted.float() * (0.6 * (1 - dxy / 0.35).clamp(0, 1) + 0.4 * (1 - torch.tanh(dxy / 0.06)))    # keep a useful gradient far from the tray
            carry = carry * torch.where(dxy > 0.025, ((self.height - 0.015) / 0.025).clamp(0, 1), 1.0)      # approaching the tray only counts when lifted high enough
            near = (1 - (dxy - 0.010).clamp(0) / 0.018).clamp(0, 1) * self.lifted.float()
            lift = torch.maximum(lift, near)                # no height requirement above the tray, so lowering is worthwhile
            m4 = torch.atan2(self.Rb[:, 1, 0], self.Rb[:, 0, 0]) - torch.atan2(self.Rt[:, 1, 0], self.Rt[:, 0, 0])
            square = 0.5 + 0.5 * torch.cos(4 * m4)                      # box and tray must be aligned to lie flat
            turn = torch.atan2(torch.sin(4 * m4), torch.cos(4 * m4)) / 4
            level = torch.exp(-((1 - self.Rb[:, 2].abs().max(-1).values) / 0.03))       # keep the box level: 0.6 at 10 deg, 0.13 at 20 deg
            aim = 0.15 * square + 0.3 * torch.exp(-(turn / 0.10) ** 2) + 0.3 * torch.exp(-(dxy / 0.006) ** 2) + 0.25 * level      # align, level and center before releasing, so the box does not lean on the wall
            lower = near * aim * (1 - ((self.height - 0.01).clamp(0) / 0.08)).clamp(0, 1)
            free = ~self.lifted & ~self.inside
            pre = reach * (0.3 + 0.7 * pose) + 0.25 * opened * free * (self.d > 0.02)
            r = pre + 1.5 * lift + 2.5 * carry * (0.8 + 0.2 * square) + 1.6 * lower
            # After placing: released > still held; then return home
            clean = 0.6 * (1 - (self.rel_h - 0.020).clamp(0) / 0.045).clamp(0) + 0.4 * torch.exp(-((self.rel_h - 0.020).clamp(0) / 0.010))      # every bit lower pays a little, so it does not get stuck
            clean = clean * (0.5 + 0.5 * torch.exp(-((self.rel_v - 0.03).clamp(0) / 0.15)))     # gentle placement = 1, thrown = 0
            e = (self.q[:, :5] - self.home[:5]).abs()
            home = 0.6 * (1 - e.mean(-1) / 1.6).clamp(0, 1) + 0.4 * torch.exp(-self.home_err / 0.3)
            closed = 1 - (self.q[:, 5] + 0.1).clamp(0, 1)
            done = 9.0 + 1.5 * (self.Rb[:, 2].abs().max(-1).values > 0.99) + 4.0 * home + 0.5 * home * closed
            done = done - 7.0 * (1 - clean)
            low = (1 - (self.height - 0.004).clamp(0) / 0.024).clamp(0, 1)
            r = torch.where(self.inside, 6.6 + 1.6 * aim + 0.8 * low + 1.0 * opened * (self.height < 0.012), r)      # each stage must score higher than the previous one, or it stops halfway
            r = torch.where(self.was_placed, done, r)
            # Penalties: jitter, speed, pressing the desk, pushing the tray
            smooth = (self.act - self.prev_act).square().sum(-1)
            tray_move = (self.tp[:, :2] - self.tray0[:, :2]).norm(dim=-1)
            tray_tilt = 1 - self.Rt[:, 2, 2]
            r = r - 0.12 * smooth - 0.02 * self.act.square().sum(-1) - 0.01 * self.qd.square().sum(-1)
            r = r - 250 * (0.004 - self.jaw).clamp(0, 0.01) - 8 * tray_move.clamp(0, 0.06) / 0.03 - 4 * tray_tilt
            # Lift straight up before moving: no sideways motion while below the tray rim; lowering is allowed only above the tray
            drag = (self.d < 0.045) * (dxy > 0.025) * ((0.040 - self.height) / 0.012).clamp(0, 1) * (v - 0.03).clamp(0, 0.3)
            self.dragged += (self.d < 0.045) * (dxy > 0.025) * (self.height < 0.020) * v / HZ
            r = r - 80.0 * drag - 0.4 * self.over.sum(-1)         # out-of-range commands cost too, otherwise saturated actions stop learning
            r = r - 6.0 * (self.dragged / 0.07).clamp(0, 1) - 2.0 * ((self.dragged - 0.010) / 0.015).clamp(0, 1)      # the farther the box is dragged, the less every later step pays
            r = r - 15.0 * self.cross * (1 - clean)               # dropping from height or while moving is penalized immediately
            r = r - 1.0 * (self.q[:, 5] - 0.85).clamp(0)          # no need to open the gripper wide
            gentle = (self.rel_h < 0.032) & (self.rel_v < 0.15)          # tray rim is 24 mm high: releasing at rim height is fine
            clear = (self.dragged < 0.045) & (tray_move < 0.012)          # no dragging on the desk, no pushing the tray
            self.success_now = self.was_placed & gentle & clear & (self.home_err < 0.30) & (tray_tilt < 0.02) & (self.q[:, 5] < 0.35)
            self.stats["lifted"] = torch.maximum(self.stats["lifted"], self.lifted.float())
            self.stats["placed"] = self.was_placed.float()
            self.stats["gentle"] = (self.was_placed & gentle).float()
            self.stats["clear"] = (self.was_placed & clear).float()
            self.stats["success"] = self.success_now.float()
            return r / HZ

        def _get_dones(self):
            self._compute()
            lost = (self.bp[:, 2] < TABLE_Z - 0.03) | (self.bp[:, 0] > 0.50) | (self.bp[:, 1].abs() > 0.4) \
                | (self.bp[:, 0] < 0.06) | (self.tp[:, 2] < TABLE_Z - 0.03)
            return lost, self.episode_length_buf >= self.max_episode_length - 1

        # ---------- reset ----------
        def _reset_idx(self, ids):
            d = self.device
            ids = torch.arange(self.num_envs, device=d) if ids is None else torch.as_tensor(ids, device=d)
            self.extras.setdefault("log", {})
            if self.common_step_counter > 0:
                full = self.from_start[ids] if hasattr(self, "from_start") else torch.ones(len(ids), dtype=torch.bool, device=d)
                for k, v in self.stats.items():
                    self.extras["log"][f"All/{k}"] = v[ids].mean()
                    if full.any():
                        self.extras["log"][f"Task/{k}"] = v[ids][full].mean()
                self.last_result = (ids.clone(), self.stats["success"][ids].clone(), self.stats["placed"][ids].clone(), self.stats["lifted"][ids].clone())
            super()._reset_idx(ids)
            n, u = len(ids), lambda a, b, *s: torch.rand(len(ids), *s, device=d) * (b - a) + a
            B = self.bank[torch.randint(len(self.bank), (n,), device=d)]
            bxy, byaw, txy, tyaw = B[:, 0:2], B[:, 2], B[:, 3:5], B[:, 5]
            pick, up1, up2, place = (torch.deg2rad(B[:, i:i + 5]) for i in (6, 11, 16, 21))
            pick = pick + 0.05 * (up1 - pick)       # grasp about 8 mm above the desk
            q = self.home.repeat(n, 1)
            q[:, :5] += u(-0.06, 0.06, 5)
            q[:, 5] += u(0, 0.08)
            tgt_g = q[:, 5].clone()
            phase = torch.where(u(0, 1) < self.easy, torch.randint(1, 6, (n,), device=d), 0)
            a = u(0, 1)[:, None]
            arm = {1: up1 + (pick - up1) * a * 0.9, 2: pick, 3: pick + (up1 - pick) * a, 4: up1 + (up2 - up1) * a, 5: up2 + (place - up2) * a}
            for p, v in arm.items():
                m = phase == p
                q[m, :5] = v[m]
            q[:, 4] += ROLL_FIX * (phase > 0)
            opened, held = phase == 1, phase >= 2
            q[opened, 5] = tgt_g[opened] = u(0.5, 0.8)[opened]
            self.guard.reset(ids, (phase >= 2).long() + (phase >= 4).long(), phase == 1)
            if self.eyes:
                self.fresh[ids], self.began[ids] = True, phase >= 2
            if self.cfg.hard:
                self.pace[ids] = u(0.65, 1.0, 1)        # the real arm runs at 0.7x
            self.tip[ids, 2] = 0.04             # neutral height until the next _compute
            q[held, 5], tgt_g[held] = HOLD, GRIP0 + 0.05 * GRIP_SPAN
            free = (phase == 0)[:, None]        # full task: add a small continuous perturbation to the layout
            bxy, txy = bxy + free * u(-0.006, 0.006, 2), txy + free * u(-0.006, 0.006, 2)
            byaw = byaw + free[:, 0] * u(-0.15, 0.15)
            flip = (u(0, 1) < 0.5).float() * math.pi
            o = self.scene.env_origins[ids]
            bpos = torch.cat([bxy, torch.full((n, 1), TABLE_Z + BOX[2] / 2 + 0.0005, device=d)], -1)
            byaw2 = byaw + flip
            if held.any():                      # start with the box in hand: the box follows the gripper
                R0, p0 = self._fk(pick, ROLL_FIX)
                R1, p1 = self._fk(q[:, :5], 0.0)
                Rb0 = rot_xyzw(yaw_quat(byaw2))
                Rb1 = R1 @ R0.transpose(1, 2) @ Rb0
                pb1 = p1 + (R1 @ R0.transpose(1, 2) @ (bpos - p0)[..., None])[..., 0] + 0.002 * R1[:, :, 0]
                bq = torch.where(held[:, None], quat_from_mat(Rb1), yaw_quat(byaw2))
                bpos = torch.where(held[:, None], pb1, bpos)
            else:
                bq = yaw_quat(byaw2)
            tpos = torch.cat([txy, torch.full((n, 1), TABLE_Z + 0.0005, device=d)], -1)
            self.tray0[ids] = tpos
            full_q = self.robot.data.default_joint_pos.torch[ids].clone()
            full_q[:, self.jid] = q.clamp(self.lo, self.hi)
            zero = torch.zeros(n, 6, device=d)
            self.robot.write_joint_position_to_sim_index(position=full_q, env_ids=ids)
            self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(full_q), env_ids=ids)
            self.box.write_root_pose_to_sim_index(root_pose=torch.cat([bpos + o, bq], -1), env_ids=ids)
            self.box.write_root_velocity_to_sim_index(root_velocity=zero, env_ids=ids)
            self.tray.write_root_pose_to_sim_index(root_pose=torch.cat([tpos + o, yaw_quat(tyaw)], -1), env_ids=ids)
            self.tray.write_root_velocity_to_sim_index(root_velocity=zero, env_ids=ids)
            self.target[ids] = torch.cat([q[:, :5], tgt_g[:, None]], -1).clamp(self.lo, self.hi)
            self.prev_target[ids] = self.prev2[ids] = self.target[ids]
            self.lag[ids] = u(0, 6) if self.cfg.hard else 0.0
            self.act[ids] = self.prev_act[ids] = 0
            if "front" in self.scene.sensors and self.cfg.hard:
                self._move_front_camera(ids)
            if not hasattr(self, "from_start"):
                self.from_start = torch.ones(self.num_envs, dtype=torch.bool, device=d)
            self.from_start[ids] = phase == 0
            for v in self.stats.values():
                v[ids] = 0
            self.rel_h[ids] = self.rel_v[ids] = 0
            self.cross[ids] = self.was_near[ids] = False
            self.firm[ids] = self.dragged[ids] = 0
            if self.cfg.hard:                   # random motor stiffness per episode to cover the model-to-hardware gap
                self.robot.write_joint_stiffness_to_sim_index(stiffness=self.kp0[ids] * u(0.75, 1.3, 6), joint_ids=self.jid, env_ids=ids)
                self.robot.write_joint_damping_to_sim_index(damping=self.kd0[ids] * u(0.75, 1.4, 6), joint_ids=self.jid, env_ids=ids)

        # ---------- images ----------
        def _setup_scene(self):
            """Randomize lighting and wrist-camera mounting per environment (only with cameras)."""
            if "front" not in self.scene.sensors or not self.cfg.hard:
                return
            from pxr import Gf, UsdGeom
            from isaaclab.sim.utils.stage import get_current_stage
            st, rng = get_current_stage(), np.random.default_rng(self.cfg.seed or 0)
            for i in range(self.scene.num_envs):
                lamp = st.GetPrimAtPath(f"/World/envs/env_{i}/Lamp")
                lamp.GetAttribute("inputs:intensity").Set(float(LAMP_I * rng.uniform(0.45, 1.7)))
                lamp.GetAttribute("inputs:radius").Set(float(0.05 * rng.uniform(0.9, 1.1)))
                lamp.GetAttribute("inputs:color").Set(Gf.Vec3f(1.0, *map(float, rng.uniform(0.88, 1.06, 2))))
                lamp.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*(np.array(LAMP) + rng.uniform(-0.2, 0.2, 3)).tolist()))
                cam = st.GetPrimAtPath(f"/World/envs/env_{i}/Robot/gripper/WristCam")
                a = cam.GetAttribute("xformOp:translate")
                a.Set(a.Get() + type(a.Get())(*map(float, rng.uniform(-0.003, 0.003, 3))))
                a = cam.GetAttribute("xformOp:orient")
                q, v = a.Get(), rng.uniform(-0.012, 0.012, 3)
                a.Set((q * type(q)(1.0, *map(float, v))).GetNormalized())

        def _move_front_camera(self, ids):
            from isaaclab.utils.math import quat_from_euler_xyz, quat_mul
            if not hasattr(self, "_cam0"):
                f = CAL["front"]
                self._cam0 = (torch.tensor(f["pos"], device=self.device), quat_from_mat(torch.tensor(f["R"], device=self.device)))
            n = len(ids)
            u = lambda a: (torch.rand(n, 3, device=self.device) * 2 - 1) * a
            e = u(math.radians(0.5))
            e[:, 0] += 0.75 / (CAL["front"]["f"] / 4)              # objects sit 0.75 px lower in the real front image than in the render
            self.scene["front"].set_world_poses(self._cam0[0] + u(0.004) + self.scene.env_origins[ids],
                                                quat_mul(self._cam0[1].repeat(n, 1), quat_from_euler_xyz(e[:, 0], e[:, 1], e[:, 2])), ids, "ros")

        def images(self):
            return tuple(self.repaint(k) if hasattr(self, "Rb") and "distance_to_image_plane" in self.scene[k].data.output else self.scene[k].data.output["rgb"].torch[..., :3] for k in ("front", "wrist"))

        def repaint(self, cam):
            """Visual domain randomization with the depth image (training only): ray-traced hard shadows from a random lamp, random desk, random brightness of every surface."""
            D, n, d = self.scene[cam].data, self.num_envs, self.device
            get = lambda x: x if torch.is_tensor(x) else x.torch
            rgb, z = D.output["rgb"].torch[..., :3].float() / 255, D.output["distance_to_image_plane"].torch[..., 0].float()
            z = torch.nan_to_num(z, posinf=5.0).clamp(0, 5)
            if not hasattr(self, "look"):
                self.look = {}
            L = self.look
            new = torch.rand(n, device=d) < (0.03 if L else 2.0)                       # new look every few seconds
            def r(name, a, b, k):
                v = torch.rand(n, k, device=d) * (b - a) + a
                L[name] = torch.where(new[:, None], v, L[name]) if name in L else v
                return L[name]
            if cam == "wrist":                                                         # both cameras see the same scene
                new = torch.zeros_like(new)
            lamp = torch.tensor(LAMP, device=d) + (r("lamp", -1, 1, 3) * torch.tensor([0.35, 0.35, 0.2], device=d))
            K = get(D.intrinsic_matrices)
            H, W = z.shape[1:]
            yy, xx = torch.meshgrid(torch.arange(H, device=d) + 0.5, torch.arange(W, device=d) + 0.5, indexing="ij")
            ray = torch.stack([(xx - K[0, 0, 2]) / K[0, 0, 0], (yy - K[0, 1, 2]) / K[0, 1, 1], torch.ones_like(xx)], -1).reshape(-1, 3)
            Rc = rot_xyzw(get(D.quat_w_ros))
            P = (ray * z.reshape(n, -1, 1)) @ Rc.transpose(1, 2) + (get(D.pos_w) - self.scene.env_origins)[:, None]
            half = lambda *v: torch.tensor(v, device=d) / 2
            local = lambda p, R, c: (p - c[:, None]) @ R
            pb, pt = local(P, self.Rb, self.bp), local(P, self.Rt, self.tp)
            on_box = (pb.abs() < half(*BOX) + 0.0025).all(-1)
            on_tray = ((pt[..., :2].abs() < TRAY_SEE / 2 + 0.002).all(-1)) & (pt[..., 2] > 0.0012) & (pt[..., 2] < TRAY_SEE_H + 0.002) & ~on_box
            desk = (P[..., 2] < TABLE_Z + 0.002) & ~on_tray & ~on_box
            # ---- shadows ----
            walls = [(half(0.0015, TRAY_SEE, TRAY_SEE_H), torch.tensor([s * TRAY_SEE / 2, 0, TRAY_SEE_H / 2], device=d)) for s in (-1, 1)]
            walls += [(half(TRAY_SEE, 0.0015, TRAY_SEE_H), torch.tensor([0, s * TRAY_SEE / 2, TRAY_SEE_H / 2], device=d)) for s in (-1, 1)]
            bones = self.robot.data.body_link_pose_w.torch[:, :, :3] - self.scene.env_origins[:, None]
            gp = bones[:, self.gid]
            arm = [(gp, self.tip, 0.011), (gp, gp + (gp - self.tip) * 0.8, 0.028), (self.tip + self.open_dir * (0.01 + 0.06 * self.q[:, 5:6]), gp + self.open_dir * 0.02, 0.009)]
            def hit(o, v, h):                                                          # segment o -> o + v against a box of half size h
                iv = 1 / torch.where(v.abs() < 1e-6, torch.full_like(v, 1e-6), v)
                a, b = (-h - o) * iv, (h - o) * iv
                return torch.minimum(a, b).amax(-1).clamp(min=0) < torch.maximum(a, b).amin(-1).clamp(max=1)
            dark, size = torch.zeros(P.shape[:2], device=d), r("size", 0, 1, 1)
            for q in (lamp,):
                v = q[:, None] - P
                o = P + v * (0.003 / v.norm(dim=-1, keepdim=True))
                v = q[:, None] - o
                s = hit((o - self.bp[:, None]) @ self.Rb, v @ self.Rb, half(*BOX))
                ot, vt = (o - self.tp[:, None]) @ self.Rt, v @ self.Rt
                for h, c in walls:
                    s |= hit(ot - c, vt, h)
                for a, b, rad in arm:                                                  # closest distance between the light ray and an arm segment
                    u, w0 = (b - a)[:, None], o - a[:, None]
                    A, B, C, E, F = (v * v).sum(-1), (u * v).sum(-1), (u * u).sum(-1), (v * w0).sum(-1), (u * w0).sum(-1)
                    k = ((B * F - C * E) / (A * C - B * B).clamp(min=1e-9)).clamp(0, 1)
                    m = ((F + B * k) / C).clamp(0, 1)
                    k = ((B * m - E) / A).clamp(0, 1)
                    s |= (w0 + v * k[..., None] - u * m[..., None]).norm(dim=-1) < rad
                dark += s.float()
            m = dark.reshape(n, 1, H, W)                                               # soft edge of random width
            blur = torch.nn.functional.avg_pool2d(torch.nn.functional.pad(m, (2, 2, 2, 2), mode="replicate"), 5, 1)
            dark = torch.lerp(m, blur, size[..., None, None]).reshape(n, -1)
            # ---- surfaces ----
            y = rgb.reshape(n, -1, 3)
            w = desk.float()[..., None]
            mean = (y * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1)
            paint = r("desk", 0.2, 1.0, 1) * (1 + r("tint", -0.07, 0.07, 3))
            grain = (y.mean(-1, keepdim=True) / mean.mean(-1, keepdim=True).clamp(min=0.05)).clamp(0.3, 2.0) ** r("grain", 0.0, 1.0, 1)[:, None]
            y = torch.where(desk[..., None] & (r("repaint", 0, 1, 1)[:, None] < 0.8), paint[:, None] * grain, y)
            f = (pb / half(*BOX)).abs().argmax(-1) * 2 + (torch.gather(pb, 2, (pb / half(*BOX)).abs().argmax(-1, keepdim=True))[..., 0] > 0)
            gain = torch.gather(r("faces", 0.6, 1.5, 6), 1, f)
            y = torch.where(on_box[..., None], (1 - (1 - y) * r("label", 0.55, 1.0, 1)[:, None]) * gain[..., None], y)
            y = torch.where(on_tray[..., None], y * torch.where(pt[..., 2] < 0.005, r("paper", 0.7, 1.5, 1), r("wall", 0.7, 1.5, 1))[..., None], y)
            spot = r("spot", -0.15, 0.15, 2) + torch.tensor([0.22, 0.05], device=d)
            fall = torch.exp(-((P[..., :2] - spot[:, None]) ** 2).sum(-1) / (2 * r("wide", 0.13, 0.6, 1) ** 2))
            light = torch.lerp(torch.ones_like(fall), fall * 1.3, r("fade", 0, 1, 1))
            light = light * (1 - dark * r("deep", 0.1, 0.92, 1) * (desk | on_box | on_tray))
            soft = torch.nn.functional.avg_pool2d(torch.nn.functional.pad((y * light[..., None]).reshape(n, H, W, 3).permute(0, 3, 1, 2), (1, 1, 1, 1), mode="replicate"), 3, 1)
            y = torch.lerp((y * light[..., None]).reshape(n, H, W, 3), soft.permute(0, 2, 3, 1), 0.5)
            return (y.clamp(0, 1) * 255).to(torch.uint8)

        def truth(self):
            """Ground truth used as training labels (never an input of the vision network)"""
            yb = torch.atan2(self.Rb[:, 1, 0], self.Rb[:, 0, 0]) * 2
            yt = torch.atan2(self.Rt[:, 1, 0], self.Rt[:, 0, 0]) * 4
            return torch.cat([(self.bp - torch.tensor([0.24, 0.03, 0.03], device=self.device)) * 10, torch.cos(yb)[:, None], torch.sin(yb)[:, None],
                              (self.tp[:, :2] - torch.tensor([0.245, -0.055], device=self.device)) * 10, torch.cos(yt)[:, None], torch.sin(yt)[:, None],
                              self.lifted[:, None].float(), self.was_placed[:, None].float()], 1)

        def act_to_goal(self, act):
            """Action -> next joint target"""
            t = (self.target + act.clamp(-1, 1) * self.step_max).clamp(self.lo, self.hi)
            t[:, :5] = torch.maximum(torch.minimum(t[:, :5], self.q[:, :5] + 0.35), self.q[:, :5] - 0.35)
            return t

        def _fk(self, q5, roll_fix):
            """Batched forward kinematics in base_link; returns gripper rotation and tip position."""
            if not hasattr(self, "_chain"):
                self._chain = [torch.tensor(T, device=self.device, dtype=torch.float32) for T in json.loads((ASSETS / "chain.json").read_text())]
            T = torch.eye(4, device=self.device).repeat(len(q5), 1, 1)
            q5 = q5.clone()
            q5[:, 4] += roll_fix
            for k, M in enumerate(self._chain):
                c, s = torch.cos(q5[:, k]), torch.sin(q5[:, k])
                Z = torch.eye(4, device=self.device).repeat(len(q5), 1, 1)
                Z[:, 0, 0], Z[:, 0, 1], Z[:, 1, 0], Z[:, 1, 1] = c, -s, s, c
                T = T @ M @ Z
            return T[:, :3, :3], T[:, :3, 3] + T[:, :3, :3] @ self.tip_l

    return PickPlaceEnv


def ppo_cfg(iters):
    from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
    net = dict(hidden_dims=[256, 256, 128], activation="elu", obs_normalization=True)
    from importlib.metadata import version
    from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
    return handle_deprecated_rsl_rl_cfg(RslRlOnPolicyRunnerCfg(
        num_steps_per_env=24, max_iterations=iters, save_interval=40, experiment_name="so101_teacher",
        obs_groups={"actor": ["policy"], "critic": ["critic"]}, clip_actions=1.0,
        actor=RslRlMLPModelCfg(**net, distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.6)),
        critic=RslRlMLPModelCfg(**net),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.001, num_learning_epochs=5,
            num_mini_batches=6, learning_rate=5e-4, schedule="adaptive", gamma=0.985, lam=0.95, desired_kl=0.012, max_grad_norm=1.0)), version("rsl-rl-lib"))


def cmd_teacher(argv):
    p = argparse.ArgumentParser(prog="so101_rl.py teacher")
    p.add_argument("--envs", type=int, default=4096)
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--resume", help="continue from a model_*.pt")
    a, rest = p.parse_known_args(argv)
    args = launcher(rest or ["--headless"])
    from isaaclab.app import launch_simulation
    cfg = env_cfg(a.envs)
    out = RUNS / time.strftime("teacher_%m%d_%H%M")
    with launch_simulation(cfg, args):
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, create_rsl_rl_runner
        env = env_class()(cfg)
        env.use_eyes(0.8)
        runner = create_rsl_rl_runner(RslRlVecEnvWrapper(env, clip_actions=None), ppo_cfg(a.iters), str(out))
        if a.resume:
            runner.load(a.resume)
        print("log folder", out, flush=True)
        runner.learn(a.iters, init_at_random_ep_len=True)
        (RUNS / "teacher.pt").write_bytes((out / f"model_{runner.current_learning_iteration}.pt").read_bytes())
        env.close()


# ==================== vision training ====================
def load_teacher(path, device):
    """path: checkpoint file, or weights that are already loaded"""
    d = path if isinstance(path, dict) else torch.load(path, map_location=device, weights_only=True)["actor_state_dict"]
    d = {k: v.to(device) for k, v in d.items()}
    W = [(d[f"mlp.{i}.weight"], d[f"mlp.{i}.bias"]) for i in (0, 2, 4, 6)]
    mean, std = d["obs_normalizer._mean"], d["obs_normalizer._std"] + 0.01

    def policy(x):
        x = (x - mean) / std
        for k, (w, b) in enumerate(W):
            x = torch.nn.functional.linear(x, w, b)
            x = torch.nn.functional.elu(x) if k < 3 else x
        return x.clamp(-1, 1)
    return policy


def augment(x, move=1.0):
    """uint8 (B,H,W,3) -> randomized 0-1 image: small shift, rotation and scale (times move; too much hurts localization), brightness, color, light patches, occlusion, blur, noise"""
    F = torch.nn.functional
    B, H, W, _ = x.shape
    d = x.device
    u = lambda a, b, *s: torch.rand(B, *s, device=d) * (b - a) + a
    x = x.permute(0, 3, 1, 2).float() / 255
    a, s = u(-0.04, 0.04) * move, 1 + u(-0.05, 0.05) * move
    c, n = torch.cos(a) * s, torch.sin(a) * s
    T = torch.stack([torch.stack([c, -n * H / W, u(-0.04, 0.04) * move], 1), torch.stack([n * W / H, c, u(-0.04, 0.04) * move], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(T, x.shape, align_corners=False), padding_mode="border", align_corners=False)
    x = x * F.interpolate(u(-0.9, 0.6, 1, 3, 4).exp(), (H, W), mode="bicubic", align_corners=False).clamp(0.2, 2.2)      # light patches and shadows
    x = x * u(0.65, 1.5, 1, 1, 1) * u(0.88, 1.12, 3, 1, 1)
    g = x.mean(1, keepdim=True)
    x = g + (x - g) * u(0.35, 1.35, 1, 1, 1)
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * u(0.75, 1.6, 1, 1, 1) + m).clamp(1e-3, 1) ** u(0.75, 1.3, 1, 1, 1)
    yy, xx = torch.meshgrid(torch.arange(H, device=d), torch.arange(W, device=d), indexing="ij")
    for _ in range(2):                                                  # random blobs: hands, cables, clutter
        cx, cy, w, h = u(0, W, 1, 1), u(0, H, 1, 1), u(5, 24, 1, 1), u(5, 24, 1, 1)
        on = ((xx - cx).abs() < w) & ((yy - cy).abs() < h) & (u(0, 1, 1, 1) < 0.25)
        x = torch.where(on[:, None], u(0, 1, 3, 1, 1), x)
    blur = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    x = torch.lerp(x, blur, u(0, 1.2, 1, 1, 1))
    return (x + torch.randn_like(x) * u(0, 0.04, 1, 1, 1)).clamp(0, 1)


def camera_look(x):
    """What cheap cameras do and the renderer does not: different desk patterns, overexposure with glow, sharpening halos, soft focus. uint8 in, uint8 out."""
    F = torch.nn.functional
    B, H, W, _ = x.shape
    d = x.device
    u = lambda a, b, *s: torch.rand(B, *(s or (1, 1, 1)), device=d) * (b - a) + a
    y = x.permute(0, 3, 1, 2).float() / 255
    for h, w, k in ((4, 6, 0.10), (15, 20, 0.08), (60, 12, 0.06), (60, 80, 0.05)):        # patterns at several scales, also streaks
        y = y + F.interpolate(torch.randn(B, 1, h, w, device=d), (H, W), mode="bilinear", align_corners=False) * k * u(0, 1) * (u(0, 1) < 0.5)
    y = y.clamp(0, 1) * torch.exp(u(-0.5, 0.6)) * u(0.85, 1.15, 3, 1, 1)
    glow = F.avg_pool2d(F.pad((y - 0.9).clamp(0, 1), (4, 4, 4, 4), mode="replicate"), 9, 1)
    y = (y + glow * u(0, 1.0)).clamp(0, 1)
    blur = F.avg_pool2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), 3, 1)
    y = torch.where(u(0, 1) < 0.7, y + (y - blur) * u(0, 2.0), blur)
    keep = u(0, 1) < 0.2                                    # some frames stay as rendered
    y = torch.where(keep, x.permute(0, 3, 1, 2).float() / 255, y)
    return (y.clamp(0, 1) * 255).permute(0, 2, 3, 1).to(torch.uint8)


def leader_arm(x):
    """The real front view can show a second arm and its shadow in the top-right corner. Draw random orange parts and soft shadows there."""
    B, H, W, _ = x.shape
    d = x.device
    u = lambda a, b, *s: torch.rand(B, *(s or (1, 1)), device=d) * (b - a) + a
    yy, xx = torch.meshgrid(torch.arange(H, device=d).float(), torch.arange(W, device=d).float(), indexing="ij")
    y, on = x.float(), u(0, 1) < 0.7
    sh = torch.sigmoid((((xx - u(125, 165)) / u(12, 40)) ** 2 + ((yy - u(-10, 40)) / u(15, 50)) ** 2 - 1) * 3)
    y = torch.where(on[..., None], y * (1 - (1 - sh) * u(0.1, 0.8))[..., None], y)
    for _ in range(2):
        cx, cy, a, l, w = u(128, 165), u(-12, 14), u(-1.6, 1.6), u(6, 24), u(3, 9)
        s, t = (xx - cx) * a.cos() + (yy - cy) * a.sin(), -(xx - cx) * a.sin() + (yy - cy) * a.cos()
        m = torch.sigmoid((l - s.abs()) / 0.8) * torch.sigmoid((w - t.abs()) / 0.8) * on * (u(0, 1) < 0.8)
        col = torch.tensor([235.0, 95.0, 25.0], device=d) * u(0.3, 1.15, 1, 1, 1) * u(0.85, 1.15, 1, 1, 3)
        y = torch.lerp(y, col.expand_as(y), m[..., None])
    return y.clamp(0, 255).to(torch.uint8)


class Buffer:
    """Replay buffer in host memory; overwrites the oldest entries when full"""

    def __init__(self, cap):
        self.cap, self.n, self.i = cap, 0, 0
        self.img = torch.empty(cap, 2, IMG_H, IMG_W, 3, dtype=torch.uint8)
        self.vec = torch.empty(cap, 6 + 6 + 11)

    def add(self, f, w, vec):
        k = torch.arange(self.i, self.i + len(f)) % self.cap
        self.img[k, 0], self.img[k, 1], self.vec[k] = f.cpu(), w.cpu(), vec.cpu()
        self.i, self.n = int((self.i + len(f)) % self.cap), min(self.cap, self.n + len(f))

    def sample(self, b, device):
        k = torch.randint(self.n, (b,))
        im = self.img[k].to(device)
        return im[:, 0], im[:, 1], self.vec[k].to(device)


def soft_grip(env, q, soft):
    """A real paper box dents: the gripper reads lower than on a rigid box, but it is still blocked and never passes the motor target"""
    grip = (env.d < 0.035) & (env.q[:, 5] < HOLD + 0.10)
    sink = torch.maximum(q[:, 5] - soft, env.target[:, 5] + 0.04)
    return torch.where(grip, torch.minimum(q[:, 5], sink), q[:, 5])


class Pilot:
    """Drives the simulated arm from images: frames may arrive one step late and joint readings have a constant bias, as on the real arm"""

    def __init__(self, env, hard=True):
        self.env, self.hard, n, d = env, hard, env.num_envs, env.device
        self.bias, self.late = torch.zeros(n, 6, device=d), torch.zeros(n, dtype=torch.bool, device=d)
        self.soft = torch.zeros(n, device=d)            # a soft paper box dents: the gripper closes further than on a rigid one
        self.last = [x.clone() for x in env.images()]
        self.renew(torch.ones(n, dtype=torch.bool, device=d))

    def renew(self, m):
        if self.hard and m.any():
            k = int(m.sum())
            self.bias[m] = torch.randn(k, 6, device=m.device) * torch.tensor([0.02] * 5 + [0.04], device=m.device)
            self.soft[m] = torch.rand(k, device=m.device) * 0.26
            self.late[m] = torch.rand(k, device=m.device) < 0.5

    def see(self):
        now = self.env.images()
        fresh = (self.env.episode_length_buf <= 1)
        m = (self.late & ~fresh)[:, None, None, None]
        out = [torch.where(m, a, b) for a, b in zip(self.last, now)]
        self.last = [x.clone() for x in now]
        e, q = self.env, self.env.q + self.bias
        if hasattr(e, "d"):
            q[:, 5] = soft_grip(e, q, self.soft)
        return *out, q


class Tracker:
    """Images and joint angles -> box and tray poses -> the 48 inputs of the action network. Shared by sim and real; never touches simulator ground truth."""

    def __init__(self, n, device, empty=0.02, look=0.0, twist=0.0):
        self.look, self.twist = look, twist             # The soft box is not squared up by the real jaws: trust the image for yaw (look) and compensate the fixed twist at release (twist, rad)
        z = lambda *k: torch.zeros(n, *k, device=device)
        self.n, self.dev, self.empty = n, device, empty         # empty: gripper closed below this value = nothing in hand
        self.chain = [torch.tensor(T, device=device, dtype=torch.float32) for T in json.loads((ASSETS / "chain.json").read_text())]
        self.tip_l = torch.tensor(TIP, device=device)
        self.box, self.by, self.tray, self.ty = z(2), z(2), z(2), z(2)          # box xy, (cos2t, sin2t); tray xy, (cos4t, sin4t)
        self.age, self.grab, self.lost, self.free, self.again = z(), z(), z(), z(), z()
        self.held, self.done = z().bool(), z().bool()
        self.rp, self.rR, self.q, self.tip0 = z(3), z(3, 3), z(6), z(3)

    def reset(self, m):
        for v in (self.age, self.grab, self.lost, self.free, self.again):
            v[m] = 0
        self.held[m] = self.done[m] = False

    def fk(self, q):
        T = torch.eye(4, device=self.dev).repeat(len(q), 1, 1)
        for k, M in enumerate(self.chain):
            c, s = torch.cos(q[:, k]), torch.sin(q[:, k])
            Z = torch.eye(4, device=self.dev).repeat(len(q), 1, 1)
            Z[:, 0, 0], Z[:, 0, 1], Z[:, 1, 0], Z[:, 1, 1] = c, -s, s, c
            T = T @ M @ Z
        return T[:, :3, :3], T[:, :3, 3] + T[:, :3, :3] @ self.tip_l

    def __call__(self, aux, q, target, act):
        """aux: network estimates (n,11); q: joint readings; target: current joint target; act: previous action"""
        R, tip = self.fk(q)
        new = self.age == 0
        self.q[new], self.tip0[new] = q[new], tip[new]
        qd, v = (q - self.q) * HZ, (tip - self.tip0).norm(dim=-1) * HZ
        od = R[:, :, 0]
        grasp = tip + GRASP * od
        c = lambda i, o: aux[:, i:i + 2] * 0.1 + torch.tensor(o, device=self.dev)
        see_box, see_tray = c(0, (0.24, 0.03)), c(5, (0.245, -0.055))
        unit = lambda x: x / x.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        # Tray and free box: average over images, so the estimate improves with time
        near = (grasp[:, :2] - self.box).norm(dim=-1) < 0.045
        ab = torch.maximum(1 / (self.age + 1), torch.where(near, 0.12, 0.30))[:, None] * (~self.held)[:, None]
        at = torch.maximum(1 / (self.age + 1), torch.tensor(0.12, device=self.dev))[:, None]
        self.box, self.by = self.box + ab * (see_box - self.box), self.by + ab * (unit(aux[:, 3:5]) - self.by)
        self.tray, self.ty = self.tray + at * (see_tray - self.tray), self.ty + at * (unit(aux[:, 7:9]) - self.ty)
        yaw = torch.atan2(self.by[:, 1], self.by[:, 0]) / 2
        rest = TABLE_Z + BOX[2] / 2
        # Held: the gripper is blocked and the box is at the grasp point
        stuck = (q[:, 5] < 0.46) & ((q[:, 5] - self.q[:, 5]).abs() < 0.03) & (q[:, 5] - target[:, 5] > 0.03) & (q[:, 5] > self.empty)
        close = ((grasp[:, :2] - self.box).norm(dim=-1) < 0.035) & (grasp[:, 2] < rest + 0.035)
        self.grab = torch.where(stuck & close & ~self.held, self.grab + 1, 0)
        # Recover from a false release: gripper still blocked and the image says held
        seen = torch.cat([see_box, aux[:, 2:3] * 0.1 + 0.03], 1)
        self.again = torch.where(~self.held & stuck & (aux[:, 9] > 0.7) & ((seen - grasp).norm(dim=-1) < 0.045), self.again + 1, 0)
        redo = self.again >= 3
        take = (self.grab >= 2) | redo
        if take.any():                                  # a held box has its short side against both jaws, which is more accurate than the image
            y2 = torch.atan2(-od[:, 0], od[:, 1])
            y2 = torch.where(torch.cos(y2 - yaw) < 0, y2 + math.pi, y2)
            Rb = rot_xyzw(yaw_quat(y2))
            p = torch.where(redo[:, None], seen, torch.cat([self.box, torch.full((self.n, 1), rest, device=self.dev)], 1))
            rp = (R.transpose(1, 2) @ (p - tip)[..., None])[..., 0]
            rp[:, 0] = GRASP + 0.002
            self.rp[take], self.rR[take] = rp[take], (R.transpose(1, 2) @ Rb)[take]
            self.held |= take
            self.lost[take] = self.free[take] = 0
        hp, hR = tip + (R @ self.rp[..., None])[..., 0], R @ self.rR
        # While carrying, keep correcting the box pose in the gripper from images (the jaws fix the lateral axis); faster motion = staler image = less trust
        e = (R.transpose(1, 2) @ (torch.cat([see_box, aux[:, 2:3] * 0.1 + 0.03], 1) - tip)[..., None])[..., 0] - self.rp
        fix = (self.held & (aux[:, 9] > 0.6)).float() * 0.20 * torch.exp(-v / 0.15)
        self.rp[:, 1:] = self.rp[:, 1:] + fix[:, None] * e[:, 1:].clamp(-0.02, 0.02)
        y0 = torch.atan2(hR[:, 1, 0], hR[:, 0, 0])
        dy = torch.atan2(aux[:, 4], aux[:, 3]) / 2 - y0
        dy = torch.atan2(torch.sin(2 * dy), torch.cos(2 * dy)) / 2
        turn = torch.maximum(fix, self.look * (self.held & (aux[:, 9] > 0.6)).float())
        hR = rot_xyzw(yaw_quat(turn * dy.clamp(-0.5, 0.5))) @ hR
        self.rR = torch.where(self.held[:, None, None], R.transpose(1, 2) @ hR, self.rR)
        # released or slipped
        gone = (aux[:, 9] < 0.3) & (hp[:, 2] - rest > 0.035)
        self.lost = torch.where(self.held & gone, self.lost + 1, 0)
        self.free = torch.where(self.held & ((target[:, 5] > q[:, 5] - 0.01) & (aux[:, 9] < 0.7) | (q[:, 5] < self.empty)), self.free + 1, 0)
        drop = self.held & ((q[:, 5] > 0.39) | (self.lost >= 20) | (self.free >= 2))
        self.box[drop] = hp[drop, :2]
        hy = torch.atan2(hR[:, 1, 0], hR[:, 0, 0]) * 2
        self.by[drop] = torch.stack([torch.cos(hy), torch.sin(hy)], 1)[drop]
        self.held &= ~drop
        h = self.held[:, None]
        bp = torch.where(h, hp, torch.cat([self.box, torch.full((self.n, 1), rest, device=self.dev)], 1))
        if self.twist:
            hR = rot_xyzw(yaw_quat(torch.full((self.n,), self.twist, device=self.dev))) @ hR
        Rb = torch.where(h[..., None], hR, rot_xyzw(yaw_quat(torch.atan2(self.by[:, 1], self.by[:, 0]) / 2)))
        low = (Rb.abs() @ (torch.tensor(BOX, device=self.dev) / 2))[:, 2]
        lifted = self.held & (bp[:, 2] - low - TABLE_Z > 0.02)
        t4 = torch.atan2(self.ty[:, 1], self.ty[:, 0])
        d2 = bp[:, :2] - self.tray
        ct, st = torch.cos(t4 / 4), torch.sin(t4 / 4)
        rel = torch.stack([ct * d2[:, 0] + st * d2[:, 1], -st * d2[:, 0] + ct * d2[:, 1]], 1).abs().amax(-1)
        away = (grasp - bp - torch.tensor([0, 0, -0.004], device=self.dev)).norm(dim=-1)
        self.done = ~self.held & (rel < torch.where(self.done, 0.040, 0.032)) & (self.done | (away > 0.04) | (q[:, 5] > 0.40) & (away > 0.018))
        self.done |= ~self.held & (aux[:, 10] > 0.6) & (away > 0.04) & (rel < 0.05)
        ax, o2 = unit(Rb[:, :2, 1]), unit(od[:, :2])
        cc, ss = (ax * o2).sum(-1), ax[:, 0] * o2[:, 1] - ax[:, 1] * o2[:, 0]
        qo = q.clone()
        qo[:, 5] = torch.where(self.held, q[:, 5].clamp(min=HOLD), torch.where(q[:, 5] < self.empty, torch.minimum(q[:, 5], target[:, 5]), q[:, 5]))        # a paper box dents; the action network was trained on a rigid one
        tray = torch.cat([self.tray, torch.full((self.n, 1), TABLE_Z, device=self.dev)], 1)
        self.q, self.tip0, self.age = q.clone(), tip, self.age + 1
        self.bp, self.grip_pt = bp, grasp
        return torch.cat([qo, target - qo, qd * 0.1, tip * 5, od, -R[:, :, 2], (bp - grasp) * 10, torch.stack([cc * cc - ss * ss, 2 * ss * cc], -1), Rb[:, 2],
                          (tray - bp) * 5, torch.sin(t4)[:, None], torch.cos(t4)[:, None], act, lifted[:, None].float(), self.done[:, None].float()], -1).clamp(-10, 10)


@torch.no_grad()
def rollout_eval(env, pilot, policy, steps=None, record=None):
    """Run one full episode from the start; returns the fractions (grasped, placed, finished and back home)."""
    easy, env.easy = env.easy, 0.0
    obs = env.reset()[0]["policy"]
    n, d = env.num_envs, env.device
    alive, lifted = torch.ones(n, dtype=torch.bool, device=d), torch.zeros(n, device=d)
    for t in range(int(env.max_episode_length) - 2):
        obs, _, te, to, _ = env.step(policy(obs, pilot))
        obs = obs["policy"]
        alive &= ~(te | to)
        lifted = torch.maximum(lifted, env.lifted.float())
        if record:
            record(t)
    ok = [float((v.bool() & alive).float().mean()) for v in (lifted, env.was_placed, env.success_now)]
    env.easy = easy
    env.reset()
    return ok


def seeing_policy(net, env, driver):
    """Vision network estimates poses, action network decides the motion"""
    tr = Tracker(env.num_envs, env.device)

    def f(obs, pilot):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fr, wr, q = pilot.see()
            aux = net(fr, wr, q)[1]
        tr.reset(env.episode_length_buf <= 1)
        return driver(tr(aux.float(), q, env.target, env.act))
    f.tracker = tr
    return f


@torch.no_grad()
def real_check(net, device, detail=False):
    """Pose error on recorded real photos: median box and tray error in mm before the grasp."""
    if not (ASSETS / "real_check.npz").exists():        # real photos are not in the repository (see the README, 'Checking your camera setup')
        print("   assets/real_check.npz not found, skipping the real-photo check")
        return float("nan"), float("nan")
    z = np.load(ASSETS / "real_check.npz")
    t = lambda a: torch.from_numpy(a).to(device)
    out = torch.cat([net(t(z["front"][i:i + 128]), t(z["wrist"][i:i + 128]), t(z["q"][i:i + 128]))[1].float() for i in range(0, len(z["q"]), 128)]).cpu().numpy()
    L, ph = z["label"], z["phase"]                          # 0 before grasp, 1 held, 2 placed
    box = np.hypot(out[:, 0] / 10 + 0.24 - L[:, 0], out[:, 1] / 10 + 0.03 - L[:, 1]) * 1000
    tray = np.hypot(out[:, 5] / 10 + 0.245 - L[:, 4], out[:, 6] / 10 - 0.055 - L[:, 5]) * 1000
    yaw = np.degrees(np.abs((np.arctan2(out[:, 4], out[:, 3]) / 2 - L[:, 3] + np.pi / 2) % np.pi - np.pi / 2))
    before = ph == 0
    if detail:
        print(f"{len(L)} real photos ({len(np.unique(z['ep']))} held-out episodes)")
        for n, e in (("box position before grasp, mm", box[before]), ("box yaw before grasp, deg", yaw[before]), ("tray position, mm", tray)):
            print(f"{n}: median {np.median(e):.1f}   90th percentile {np.percentile(e, 90):.1f}")
        print(f"reported as placed: before grasp {(out[before, 10] > 0.5).mean():.0%} (expect 0%), after placing {(out[ph == 2, 10] > 0.5).mean():.0%} (expect 100%)")
        print(f"reported as held: before grasp {(out[before, 9] > 0.5).mean():.0%} (expect 0%)")
    return float(np.median(box[before])), float(np.median(tray))


def cmd_student(argv):
    """Train the student in simulation only. Every frame is labeled automatically: the teacher gives its action, the simulator gives the true poses."""
    p = argparse.ArgumentParser(prog="so101_rl.py student")
    p.add_argument("--teacher", default=str(RUNS / "teacher.pt"))
    p.add_argument("--save", default=str(RUNS / "student.pt"), help="where to save the best checkpoint")
    p.add_argument("--envs", type=int, default=128)
    p.add_argument("--iters", type=int, default=600)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--buffer", type=int, default=80000)
    p.add_argument("--resume", help="continue from this student checkpoint")
    a, rest = p.parse_known_args(argv)
    args = launcher((rest or ["--headless"]) + ["--enable_cameras"])
    from isaaclab.app import launch_simulation
    cfg = env_cfg(a.envs, cameras=True)
    for c in (cfg.scene.front, cfg.scene.wrist):            # the depth image drives the visual randomization and is never an input of the student
        c.data_types = ["rgb", "distance_to_image_plane"]
    out = RUNS / time.strftime("student_%m%d_%H%M")
    huber = lambda x, y, b: torch.nn.functional.smooth_l1_loss(x.float(), y, beta=b, reduction="none")
    with launch_simulation(cfg, args):
        from torch.utils.tensorboard import SummaryWriter
        env = env_class()(cfg)
        d, n = env.device, a.envs
        driver = torch.load(a.teacher, map_location="cpu", weights_only=True)["actor_state_dict"]
        teacher, net = load_teacher(driver, d), Student(pretrained=True).to(d).to(memory_format=torch.channels_last)
        if a.resume:
            net.load_state_dict(torch.load(a.resume, map_location=d, weights_only=True)["net"])
            print("resumed from", a.resume, flush=True)
        enc = [p for k, p in net.named_parameters() if ".net." in k]
        rest_p = [p for k, p in net.named_parameters() if ".net." not in k]
        opt = torch.optim.AdamW([{"params": enc, "lr": 1.5e-4}, {"params": rest_p, "lr": 5e-4}], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, [1.5e-4, 5e-4], total_steps=a.iters * a.updates + 1, pct_start=0.05)
        log, buf, best, t0 = SummaryWriter(str(out)), Buffer(a.buffer), 0.0, time.time()
        fine = torch.tensor([2.0, 2.0, 1.5, 1, 1, 1.5, 1.5, 1, 1, 1, 1], device=d)       # positions matter more than the other outputs
        print("log folder", out, flush=True)
        env.easy = 0.25
        pilot, by_teacher = Pilot(env), torch.ones(n, dtype=torch.bool, device=d)

        def restart():
            o = env.reset()[0]["policy"]
            env.episode_length_buf[:] = torch.randint_like(env.episode_length_buf, int(env.max_episode_length) - 1)
            return o

        obs = restart()
        for it in range(a.iters):
            beta = max(0.1, (0.4 if a.resume else 1.0) - it / (0.15 * a.iters))     # the teacher drives at first, then the student gradually takes over
            net.eval()
            with torch.no_grad():
                for _ in range(8):
                    fr, wr, q = pilot.see()
                    ta = teacher(obs)
                    buf.add(fr, wr, torch.cat([q, ta, env.truth()], 1))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        so = net(fr, wr, q)[0].float()
                    act = torch.where(by_teacher[:, None], ta, so.clamp(-1, 1))
                    obs, _, te, to, _ = env.step(act + torch.randn_like(act) * 0.08)
                    obs, done = obs["policy"], te | to
                    pilot.renew(done)
                    sw = done | (torch.rand(n, device=d) < 0.02)
                    by_teacher = torch.where(sw, torch.rand(n, device=d) < beta, by_teacher)
            net.train()
            la = lx = 0.0
            for _ in range(a.updates):
                fr, wr, v = buf.sample(a.batch, d)
                q, y, aux = v[:, :6] + torch.randn(len(v), 6, device=d) * 0.005, v[:, 6:12], v[:, 12:]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    po, px = net(augment(camera_look(leader_arm(fr)), 0.25), augment(camera_look(wr), 0.6), q)
                # box held near the tray and not yet placed: needs mm accuracy, weight x3
                gap = ((aux[:, :2] - aux[:, 5:7]) * 0.1 + torch.tensor([0.24 - 0.245, 0.03 + 0.055], device=d)).norm(dim=-1)
                w = 1 + 2 * ((gap < 0.06) & (aux[:, 10] < 0.5)).float()
                l1, l2 = ((e.mean(-1) * w).sum() / w.sum() for e in (huber(po, y, 0.1), huber(px, aux, 0.02) * fine))       # 0.02 = 2 mm: keep improving errors of a few mm
                opt.zero_grad(set_to_none=True)
                (l1 + l2).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                la, lx = la + l1.item() / a.updates, lx + l2.item() / a.updates
            log.add_scalar("loss/action", la, it)
            log.add_scalar("loss/pose", lx, it)
            if it % 10 == 0:
                print(f"iter {it:4d}/{a.iters}  action {la:.4f}  pose {lx:.4f}  teacher {beta:.2f}  {(time.time() - t0) / 60:.1f} min", flush=True)
            if (it + 1) % 50 == 0 or it + 1 == a.iters:
                net.eval()
                ok = rollout_eval(env, pilot, seeing_policy(net, env, teacher))      # the policy as deployed: vision network, tracker, action network
                obs = restart()
                for k, v in zip(("lifted", "placed", "success"), ok):
                    log.add_scalar("eval/" + k, v, it)
                print(f"* iter {it + 1}, student driving: grasped {ok[0]:.1%}  placed {ok[1]:.1%}  finished {ok[2]:.1%}", flush=True)
                if (ASSETS / "real_check.npz").exists():
                    with torch.no_grad():
                        print("   real photos (test only): box error %.1f mm  tray error %.1f mm" % real_check(net, d), flush=True)
                state = {"mode": "delta", "soft": True, "net": net.state_dict(), "iter": it + 1, "eval": ok, "driver": driver}
                torch.save(state, out / "last.pt")
                if ok[1] + ok[2] >= best:
                    best = ok[1] + ok[2]
                    torch.save(state, a.save)
        env.close()


# ==================== play, record, evaluate ====================
def cmd_play(argv, evaluate=False):
    p = argparse.ArgumentParser(prog="so101_rl.py " + ("eval" if evaluate else "play"))
    p.add_argument("--teacher", action="store_true", help="use ground-truth poses instead of the cameras")
    p.add_argument("--ckpt", help="checkpoint to load")
    p.add_argument("--envs", type=int, default=256 if evaluate else 4)
    p.add_argument("--video", help="record an mp4 instead of opening a window")
    a, rest = p.parse_known_args(argv)
    cams = not a.teacher or bool(a.video)
    flags = (["--enable_cameras"] if cams else []) + (["--headless"] if evaluate or a.video else ["--viz", "kit"])
    args = launcher(rest + flags)
    from isaaclab.app import launch_simulation
    cfg = env_cfg(a.envs, cams, seed=7, show=(960, 720) if a.video else None)
    with launch_simulation(cfg, args):
        env = env_class()(cfg)
        ck = a.ckpt or str(RUNS / ("teacher.pt" if a.teacher else "student.pt"))
        if a.teacher:
            t = load_teacher(ck, env.device)
            policy = lambda obs, pilot: t(obs)
        else:
            net = Student().to(env.device).eval()
            ck = torch.load(ck, map_location=env.device, weights_only=True)
            net.load_state_dict(ck["net"])
            policy = seeing_policy(net, env, load_teacher(ck["driver"], env.device))
        env.reset()
        pilot = Pilot(env) if cams else None
        if a.video:
            import cv2
            import subprocess
            g = lambda k, i, wh: cv2.resize(env.scene[k].data.output["rgb"].torch[i, ..., :3].cpu().numpy(), wh, interpolation=cv2.INTER_CUBIC)
            ff = subprocess.Popen([str(REAL_PY.parent / "ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
                                   "-r", str(HZ), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.video], stdin=subprocess.PIPE)

            def record(t):                              # left: spectator view; right: the two cameras
                side = np.vstack([g("front", record.env, (320, 240)), g("wrist", record.env, (320, 240)), np.full((240, 320, 3), 24, np.uint8)])
                im = np.ascontiguousarray(np.hstack([g("show", record.env, (960, 720)), side]))
                for k, txt in enumerate(("front camera", "wrist camera")):
                    cv2.putText(im, txt, (970, 22 + 240 * k), cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                who = "TEACHER (PPO, privileged state)" if a.teacher else "STUDENT (images + joint angles)"
                q = np.degrees(env.q[record.env].cpu().numpy())
                for k, txt in enumerate([who, "", f"t = {t / HZ:4.1f} s"] + [f"{n:14s}{v:7.1f}" for n, v in zip(JOINTS, q)]):
                    cv2.putText(im, txt, (970, 506 + 23 * k), cv2.FONT_HERSHEY_DUPLEX, 0.46, (90, 170, 255) if k == 0 else (225, 225, 225), 1, cv2.LINE_AA)
                ff.stdin.write(im.tobytes())
            for record.env in range(a.envs):            # one environment per clip, each with a different layout
                torch.manual_seed(100 + record.env)
                print("recording", record.env + 1, "/", a.envs, [f"{v:.0%}" for v in rollout_eval(env, pilot, policy, record=record)], flush=True)
            ff.stdin.close()
            ff.wait()
            print("saved", a.video)
        elif evaluate:
            res = np.array([rollout_eval(env, pilot, policy) for _ in range(2)]).mean(0)
            print(f"* {a.envs * 2} trials: grasped {res[0]:.1%}  placed {res[1]:.1%}  finished {res[2]:.1%}", flush=True)
        else:
            env.easy = 0.0
            obs = env.reset()[0]["policy"]
            with torch.no_grad():
                while True:
                    t0 = time.time()
                    obs, _, te, to, _ = env.step(policy(obs, pilot))
                    obs = obs["policy"]
                    if pilot:
                        pilot.renew(te | to)
                    time.sleep(max(0.0, 1 / HZ - (time.time() - t0)))
        env.close()


def launcher(extra=()):
    """Parse the Isaac Lab launcher arguments."""
    from isaaclab.app import add_launcher_args
    p = argparse.ArgumentParser()
    add_launcher_args(p)
    return p.parse_known_args(list(extra))[0]


# ==================== real robot ====================
PORT, ARM_ID = DEV["port"], DEV["arm_id"]               # follower arm
CAMS = {k: (DEV[k]["path"], DEV[k]["fourcc"]) for k in ("front", "wrist")}
WRIST_K = ((339.266, 338.82, 323.558, 250.274), (0.0770232, -0.1360545, -0.00024938, -0.00175006, 0.0516322))
ARM_HZ = 90
REAL_HOME = np.array([6.0, -101.5, 92.0, 64.0, -3.5, 1.0])
OFFSET = np.array(CAL["joint_offset_deg"])
GRIP_EMPTY = 13.7                   # below this % nothing is in hand; 13 runs: empty at most 13.4, holding at least 14.0
TWIST = -9.0                        # The soft box ends up rotated by this many degrees relative to the estimate before release (median of 27 real releases); compensated in advance
GRIP_MIN = 13.0                     # tightest gripper command in %; demonstrations used about 15 % with the box stopping at 16 %; tighter crushes the box


def to_model(real):
    """LeRobot reading (deg, gripper %) -> simulation joint angles (rad)"""
    q = np.radians(np.asarray(real[:5], float) + OFFSET)
    q[4] += ROLL_FIX
    return np.r_[q, GRIP0 + real[5] / 100 * GRIP_SPAN]


def to_real(q):
    d = np.array(q[:5], float)
    d[4] -= ROLL_FIX
    return np.r_[np.degrees(d) - OFFSET, np.clip((q[5] - GRIP0) / GRIP_SPAN * 100, 0, 100)]


def tip_z(q, _c=[]):
    if not _c:
        _c.extend(np.array(T) for T in json.loads((ASSETS / "chain.json").read_text()))
    T = np.eye(4)
    for a, M in zip(q[:5], _c):
        c, s = math.cos(a), math.sin(a)
        T = T @ M @ np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    return float(T[2, 3] + T[2, :3] @ np.array(TIP))


def home_path(q0):
    """Current pose -> home pose (hardware units, one row per 1/90 s). Picks a path that keeps the jaws off the desk."""
    def seg(a, b):
        T = max(0.4, float((np.abs(b - a) / [35, 35, 35, 40, 60, 60]).max()) * 1.9)     # at most about 35 deg/s
        s = np.linspace(0, 1, int(T * ARM_HZ) + 2)[:, None]
        return a + (b - a) * s ** 3 * (10 - 15 * s + 6 * s * s)
    best = None
    for mid in (None, (None, -60.0, 35.0, 60.0, None), (None, -45.0, 10.0, 70.0, None), (None, -80.0, 60.0, 64.0, None)):
        pts = [np.array(q0, float)]
        if mid:
            pts.append(np.array([q0[k] if k > 4 or mid[k] is None else mid[k] for k in range(6)], float))
        pts.append(REAL_HOME)
        path = np.vstack([seg(a, b) for a, b in zip(pts, pts[1:])])
        z = min(tip_z(to_model(p)) for p in path[::6])
        if best is None or z > best[0] + 0.004:
            best = (z, path)
    if best[0] < min(0.012, tip_z(to_model(q0)) - 0.003):
        raise RuntimeError("Moving home from here would touch the desk. Turn the torque off, raise the arm by hand and try again")
    return best[1]


def cmd_real(argv):
    import collections
    import queue
    import signal
    import threading
    import tkinter as tk
    import customtkinter as ctk
    import cv2
    from PIL import Image, ImageTk
    p = argparse.ArgumentParser(prog="so101_rl.py real")
    p.add_argument("--sim", action="store_true", help="fake arm with the real cameras, to try the interface")
    p.add_argument("--ckpt", default=str(RUNS / "student.pt"))
    p.add_argument("--port", default=PORT)
    a = p.parse_args(argv)
    if not Path(a.ckpt).exists():
        sys.exit(f"Checkpoint {a.ckpt} not found. First run python3 {Path(__file__).resolve()} student")

    class FakeBus:
        def __init__(self):
            self.q = self.goal = REAL_HOME.copy()

        def sync_read(self, *_, **__):
            self.q = self.q + (self.goal - self.q) * 0.3
            return dict(zip(JOINTS, self.q))

        def sync_write(self, _, v, **__):
            self.goal = np.array([v[j] for j in JOINTS])
        enable_torque = disable_torque = disconnect = lambda self, *_, **__: None

    class Camera(threading.Thread):
        def __init__(self, name):
            super().__init__(daemon=True)
            self.path, self.fourcc = CAMS[name]
            self.frame, self.stamp, self.n = None, 0.0, 0
            f = CAL["front"]
            (fx, fy, cx, cy), dist = ((f["f"], f["f"], *f["c"]), (*f["k"], 0.0, 0.0)) if name == "front" else WRIST_K
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
            ideal = np.array([[(fx + fy) / 2, 0, 320], [0, (fx + fy) / 2, 240], [0, 0, 1.0]])     # Isaac Sim cameras have their optical center exactly in the middle
            self.maps = cv2.initUndistortRectifyMap(K, np.array(dist), None, ideal, (640, 480), cv2.CV_16SC2)       # undistort and recenter to match the simulation

        def run(self):
            while True:
                if not Path(self.path).exists():
                    time.sleep(1)
                    continue
                cap, fails = cv2.VideoCapture(self.path, cv2.CAP_V4L2), 0
                if self.fourcc:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                while fails < 5:
                    ok, im = cap.read()
                    if ok and im.shape[:2] == (480, 640):
                        self.frame, self.stamp, fails, self.n = cv2.remap(im[..., ::-1], *self.maps, cv2.INTER_LINEAR), time.time(), 0, self.n + 1
                    else:
                        fails += 1
                cap.release()
                time.sleep(1)

        def dark(self):
            """Lights off or lens covered: the network would guess on black images, so refuse to run"""
            f = self.frame
            return f is not None and (f[::8, ::8].mean() < 40 or f[::8, ::8].std() < 12)

        def fresh(self, age=0.4):
            return self.frame if time.time() - self.stamp < age else None

    class Arm(threading.Thread):
        """The only thread that touches the motors, 90 Hz. Modes: idle = hold, path = play a trajectory, policy = follow the policy target."""

        def __init__(self):
            super().__init__(daemon=True)
            self.bus = self.dev = None          # keep dev alive: LeRobot closes the serial port when the object is collected
            self.pos = self.goal = None
            self.torque, self.mode, self.note, self.error = False, "idle", "", ""
            self.jobs, self.estop, self.halt = queue.Queue(), threading.Event(), threading.Event()
            self.fails, self.lag, self.log = 0, None, None
            self.after = None

        def run(self):
            nxt = time.perf_counter()
            while not self.halt.is_set():
                while not self.jobs.empty():
                    try:
                        self.jobs.get()()
                    except Exception as e:
                        self.error = str(e)
                        self.mode = "idle"
                if self.bus is not None:
                    try:
                        self.tick()
                        self.fails = 0
                    except Exception:
                        self.fails += 1
                        if self.fails > 10:
                            self.error = "Lost contact with the arm. Check USB and power. Torque may still be on: support the arm before reconnecting"
                            self.disconnect(True)
                nxt = max(nxt + 1 / ARM_HZ, time.perf_counter() - 0.02)
                time.sleep(max(0, nxt - time.perf_counter()))
            self.disconnect()

        def read(self):
            v = self.bus.sync_read("Present_Position", num_retry=2)
            return np.array([v[j] for j in JOINTS], float)

        def send(self, g):
            self.hist.append(g)
            self.goal = np.mean(self.hist, 0)               # average of the last 6 targets (67 ms): smooth start and stop
            self.bus.sync_write("Goal_Position", dict(zip(JOINTS, map(float, self.goal))))
            if self.log is not None:
                self.log.append((time.perf_counter(), self.goal.copy(), self.pos.copy()))

        def tick(self):
            self.pos = self.read()
            if self.estop.is_set():
                self.estop.clear()
                if self.mode != "idle":
                    self.hold("Stopped")
            if self.mode == "path":
                self.i = min(self.i + 1, len(self.path) - 1)
                self.send(self.path[self.i])
                if self.i == len(self.path) - 1 and len(self.hist) == 6 and np.ptp(np.array(self.hist), 0).max() < 1e-6:
                    self.mode, self.note = "idle", "At home pose"
                    if self.after:
                        f, self.after = self.after, None
                        f()
            elif self.mode == "policy":
                s = min(1.0, (time.perf_counter() - self.t0) * HZ)
                self.send(self.g0 + (self.g1 - self.g0) * s)
                if time.perf_counter() - self.t0 > 0.5:
                    self.hold("Camera or compute stalled. Holding position")
            elif self.mode == "coast":                      # slow down to a stop
                self.v = self.v * 0.85
                self.send(self.hist[-1] + self.v)
                if np.abs(self.v).max() < 0.01:
                    self.mode = "idle"
            if self.mode in ("path", "policy"):
                if np.abs(self.goal - self.pos)[:5].max() > 15:
                    self.lag = self.lag or time.perf_counter()
                    if time.perf_counter() - self.lag > 0.25:
                        self.mode, self.lag, self.after = "idle", None, None
                        self.hist.clear()
                        self.send(self.pos.copy())          # stop pushing against the obstacle
                        self.error = "The arm is blocked. Holding position"
                else:
                    self.lag = None

        def hold(self, text):
            self.v = np.clip(self.hist[-1] - self.hist[-2], -1.5, 1.5) if len(self.hist) > 1 else np.zeros(6)
            self.mode, self.note, self.after = "coast", text, None

        def target(self, g):
            """New policy target (hardware units)"""
            if self.mode == "policy":
                self.g0, self.g1, self.t0 = self.hist[-1].copy() if self.hist else self.goal.copy(), g, time.perf_counter()

        def to_present(self):
            if a.sim:
                self.bus.goal = self.bus.q.copy()
            else:
                v = self.bus.sync_read("Present_Position", normalize=False, num_retry=3)
                self.bus.sync_write("Goal_Position", {j: max(0, min(4095, x)) for j, x in v.items()}, normalize=False)

        def ready(self):
            self.error, self.lag = "", None
            self.estop.clear()
            self.pos = self.read()
            start = self.goal if self.torque and self.goal is not None and np.abs(self.goal - self.pos)[:5].max() < 4 else self.pos
            if not self.torque:
                self.to_present()
                self.bus.enable_torque(num_retry=3)
                self.torque = True
            self.hist = collections.deque([start.copy()] * 6, 6)
            self.goal = start.copy()
            return start

        def go_home(self, after=None):
            if self.bus is None or self.mode != "idle":
                return
            path = home_path(self.pos)
            start = self.ready()
            path[:] = path + (start - path[0]) * np.linspace(1, 0, len(path))[:, None]
            self.path, self.i, self.after, self.mode, self.note = path, 0, after, "path", "Moving home"

        def go_policy(self):
            g = self.ready()
            self.g0 = self.g1 = g.copy()
            self.t0 = time.perf_counter()
            self.mode, self.note = "policy", "Policy running"

        def connect(self):
            self.disconnect()
            self.error = ""
            if a.sim:
                self.bus = FakeBus()
            else:
                if not os.path.exists(a.port):
                    raise RuntimeError("Follower arm not found. Check the USB cable and power")
                real = os.path.realpath(a.port)
                for q in Path("/proc").iterdir():
                    if q.name.isdigit() and int(q.name) != os.getpid() and a.port == PORT:
                        try:
                            if any(os.path.realpath(fd) == real for fd in (q / "fd").iterdir()):
                                raise RuntimeError("The follower arm is in use by another program. Close it first: " + (q / "cmdline").read_bytes().replace(b"\0", b" ").decode()[:90])
                        except OSError:
                            pass
                from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
                dev = SO101Follower(SO101FollowerConfig(port=a.port, id=ARM_ID))
                if not dev.calibration:
                    raise RuntimeError("Calibration file of the follower arm not found")
                dev.bus.connect()
                try:
                    dev.bus.disable_torque(num_retry=3)
                    if not dev.is_calibrated:
                        dev.bus.write_calibration(dev.calibration)
                    self.dev, self.bus = dev, dev.bus
                    self.to_present()
                    dev.configure()
                    dev.bus.disable_torque(num_retry=3)
                except Exception:
                    self.dev = self.bus = None
                    dev.bus.disconnect()
                    raise
            self.torque, self.mode, self.note = False, "idle", "Connected, torque off"
            self.hist = collections.deque(maxlen=6)
            self.pos = self.read()

        def release(self):
            if self.bus is not None:
                self.mode = "idle"
                self.bus.disable_torque(num_retry=3)
                self.torque, self.goal, self.note = False, None, "Torque off"

        def disconnect(self, keep=False):
            if self.bus is not None:
                try:
                    self.bus.disconnect(not keep)
                except Exception:
                    pass
            self.dev = self.bus = self.pos = self.goal = None
            self.torque, self.mode, self.after = False, "idle", None

    class Brain(threading.Thread):
        """Every 1/15 s: two images + six angles -> next target. When idle it only shows its estimates."""

        def __init__(self, arm, cams):
            super().__init__(daemon=True)
            self.arm, self.cams = arm, cams
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.net = Student().to(self.dev).eval()
            ck = torch.load(a.ckpt, map_location=self.dev, weights_only=True)
            self.net.load_state_dict(ck["net"])
            self.driver = load_teacher(ck["driver"], "cpu") if "driver" in ck else None      # vision network sees, action network acts
            self.soft = ck.get("soft", False)               # whether this model was trained with a denting box
            self.step, self.floor = STEP.numpy(), Floor(dtype=torch.float64)
            self.aux, self.speed, self.ms, self.error = None, 0.7, 0.0, ""
            self.reset()

        def reset(self):
            self.prev, self.t0, self.away, self.near, self.opened = None, time.time(), False, 0, False
            self.guard = Guard()
            self.eyes, self.last = Tracker(1, "cpu", empty=GRIP0 + GRIP_EMPTY / 100 * GRIP_SPAN, look=0.5, twist=math.radians(TWIST)), np.zeros(6)
            rec, self.rec = getattr(self, "rec", []), []
            if len(rec) > 5:
                threading.Thread(target=self.save, args=(rec, self.arm.note, self.arm.error), daemon=True).start()

        def save(self, rec, note, error):
            """Save every run (images, angles, targets, network outputs) so failures can be analyzed"""
            out = RUNS / ("sim_log" if a.sim else "real_log")
            out.mkdir(exist_ok=True)
            k = ("t", "front", "wrist", "pos", "goal", "act", "aux", "est")
            np.savez_compressed(out / time.strftime("%m%d_%H%M%S.npz"), note=note, error=error, speed=self.speed, **{n: np.array(v) for n, v in zip(k, zip(*rec))})

        def run(self):
            nxt = time.perf_counter()
            while True:
                nxt = max(nxt + 1 / HZ, time.perf_counter())
                try:
                    self.think()
                    self.error = ""
                except Exception as e:
                    self.error = f"{type(e).__name__}: {e}"
                time.sleep(max(0, nxt - time.perf_counter()))

        def think(self):
            f, w, pos = self.cams["front"].fresh(), self.cams["wrist"].fresh(), self.arm.pos
            if f is None or w is None or self.cams["front"].dark() or self.cams["wrist"].dark():
                self.aux = None
                if self.arm.mode == "policy":
                    self.arm.jobs.put(lambda: self.arm.mode == "policy" and self.arm.hold("Image too dark or lost. Stopped"))
                return
            t = time.perf_counter()
            q = to_model(pos if pos is not None else REAL_HOME)
            self.opened |= pos is not None and pos[5] > 30
            if self.opened and not self.soft:
                q[5] = max(q[5], 0.315)                     # older models only saw a rigid box: do not let a dent look like an empty grasp
            small = [torch.from_numpy(cv2.resize(x, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA))[None].to(self.dev) for x in (f, w)]
            with torch.inference_mode():
                act, aux = self.net(*small, torch.tensor(q[None], dtype=torch.float32, device=self.dev))
            act, self.aux = act[0].float().cpu().numpy(), aux[0].float().cpu().numpy()
            self.ms = (time.perf_counter() - t) * 1000
            if self.arm.mode != "policy":
                return self.reset()
            if self.prev is None:
                self.prev, self.t0 = to_model(self.arm.goal), time.time()
            est = np.zeros(7)
            if self.driver:                                 # act on the estimated box and tray poses (inputs are still only images and joint angles)
                one = lambda v: torch.tensor(np.asarray(v)[None], dtype=torch.float32)
                with torch.inference_mode():
                    act = self.driver(self.eyes(one(self.aux), one(q), one(self.prev), one(self.last)))[0].numpy()
                est = np.r_[self.eyes.bp[0].numpy(), self.eyes.tray[0].numpy(), float(self.eyes.held[0]), float(self.eyes.done[0])]
            self.last = np.clip(act, -1, 1)
            g = self.prev + self.last * self.step * self.speed
            g[:5] = np.clip(g[:5], q[:5] - 0.35, q[:5] + 0.35)
            g = np.clip(g, LIMIT_LO, LIMIT_HI)
            g = self.guard(*(torch.tensor(v[None], dtype=torch.float64) for v in (self.prev, g)), torch.tensor([tip_z(q)]))[0].numpy()
            g = np.clip(self.floor(torch.tensor(self.prev[None]), torch.tensor(g[None]), torch.tensor(q[None]))[0].numpy(), LIMIT_LO, LIMIT_HI)      # keep the jaws off the desk
            self.prev = g.copy()
            if self.opened:                                 # limits only what is sent to the motor, so the box is not crushed
                g[5] = max(g[5], GRIP0 + GRIP_MIN / 100 * GRIP_SPAN)
            self.arm.target(to_real(g))
            self.rec.append((time.time() - self.t0, *(x[0].cpu().numpy() for x in small), pos.copy(), to_real(g), act, self.aux, est))
            err = np.abs(q[:5] - HOME.numpy()[:5]).max()
            self.away |= bool(err > 0.6)
            self.near = self.near + 1 if self.away and err < 0.30 and q[5] < 0.35 else 0
            if self.near > HZ:
                self.arm.jobs.put(lambda: self.arm.hold("Done: box is in the tray" if (self.eyes.done[0] if self.driver else self.aux[10] > 0.5) else "Back home, but the box does not seem to be in the tray"))
            elif time.time() - self.t0 > 14 / self.speed + 6:
                self.arm.jobs.put(lambda: self.arm.hold("Time is up. Stopped"))

    # ---------- interface ----------
    BG, CARD, CARD2, LINE, TEXT, MUTED = "#12151a", "#1b1f27", "#262c36", "#333b47", "#e8eaed", "#8d96a5"
    ORANGE, GREEN, RED = "#ff8a3d", "#2fa866", "#e5484d"
    ctk.set_appearance_mode("dark")
    root = ctk.CTk(fg_color=BG)
    root.title("SO101 Sim-to-Real (Isaac Lab policy)" + ("  [fake arm]" if a.sim else ""))
    font = lambda s=14, b=False: ctk.CTkFont(family="Noto Sans CJK TC", size=s, weight="bold" if b else "normal")
    label = lambda m, t="", s=14, b=False, c=TEXT, **k: ctk.CTkLabel(m, text=t, font=font(s, b), text_color=c, **k)
    cams = {k: Camera(k) for k in CAMS}
    arm = Arm()
    brain = Brain(arm, cams)
    left, right = ctk.CTkFrame(root, fg_color="transparent"), ctk.CTkFrame(root, fg_color=CARD, corner_radius=12, width=330)
    left.pack(side="left", padx=(14, 7), pady=14, anchor="n")
    right.pack(side="left", padx=(7, 14), pady=14, fill="y")
    views = {}
    VW, VH = 560, 420
    for k, t in (("front", "Front camera (outlines = estimated box and tray)"), ("wrist", "Wrist camera")):
        c = ctk.CTkFrame(left, fg_color=CARD, corner_radius=12)
        c.pack(side="left", padx=(0, 12) if k == "front" else 0)
        label(c, t, 14, True).pack(anchor="w", padx=12, pady=(8, 4))
        v = tk.Label(c, bd=0, bg="#0b0d10", image=ImageTk.PhotoImage(Image.new("RGB", (VW, VH))))
        v.pack(padx=12, pady=(0, 12))
        views[k] = v
    label(right, "Policy control", 18, True).pack(anchor="w", padx=16, pady=(12, 0))
    state = label(right, "Not connected", 14, c=MUTED, wraplength=290, justify="left", anchor="w", height=62)
    state.pack(fill="x", padx=16)

    def button(text, cmd, color, hover):
        b = ctk.CTkButton(right, text=text, command=cmd, fg_color=color, hover_color=hover, font=font(15, True), height=40,
                          corner_radius=8, text_color="white", text_color_disabled="#6b7280")
        b.pack(fill="x", padx=16, pady=4)
        return b, color

    def link():
        if arm.bus is None:
            arm.jobs.put(arm.connect)
        else:
            arm.jobs.put(arm.disconnect)

    def start():                                            # move home smoothly first, then hand over to the policy
        brain.reset()
        arm.jobs.put(lambda: arm.go_home(after=arm.go_policy))
    b_link = button("Connect arm", link, CARD2, LINE)
    b_go = button("Start", start, GREEN, "#24844f")
    b_stop = button("Stop (Esc)", arm.estop.set, RED, "#b5363b")
    b_home = button("Move home", lambda: arm.jobs.put(arm.go_home), CARD2, LINE)
    b_free = button("Torque off (support the arm)", lambda: arm.jobs.put(arm.release), CARD2, LINE)
    row = ctk.CTkFrame(right, fg_color="transparent")
    row.pack(fill="x", padx=16, pady=(8, 0))
    label(row, "Speed", 14).pack(side="left")
    sp = label(row, "70 %", 14)
    sp.pack(side="right")

    def speed(v):
        brain.speed = v / 100
        sp.configure(text=f"{v:.0f} %")
    sl = ctk.CTkSlider(row, from_=40, to=100, number_of_steps=12, command=speed, button_color=ORANGE, button_hover_color="#d96d24", progress_color="#7a4a2a")
    sl.set(70)
    sl.pack(side="left", fill="x", expand=True, padx=8)
    grid = ctk.CTkFrame(right, fg_color="transparent")
    grid.pack(fill="x", padx=16, pady=(10, 4))
    cells = []
    for i, t in enumerate(("Joint", "Actual", "Target")):
        label(grid, t, 12, c=MUTED, width=(120, 80, 80)[i], anchor="w" if i == 0 else "e").grid(row=0, column=i)
    for r, t in enumerate(("1 Base pan", "2 Shoulder lift", "3 Elbow", "4 Wrist pitch", "5 Wrist roll", "6 Gripper %"), 1):
        label(grid, t, 14, width=120, anchor="w").grid(row=r, column=0)
        cells.append([label(grid, "–", 14, width=80, anchor="e", c=c) for c in (TEXT, ORANGE)])
        for k, c in enumerate(cells[-1]):
            c.grid(row=r, column=k + 1)
    info = label(right, "", 12, c=MUTED, justify="left", wraplength=290, anchor="w")
    info.pack(fill="x", padx=16, pady=(4, 12))
    R, C0, (cx, cy) = np.array(CAL["front"]["R"]), np.array(CAL["front"]["pos"]), (320, 240)

    def outline(img, x, y, yaw, L, W, z, color):            # project a rectangle in meters back into the front image
        c, s = math.cos(yaw), math.sin(yaw)
        P = np.array([[x + c * u * L / 2 - s * v * W / 2, y + s * u * L / 2 + c * v * W / 2, z] for u, v in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
        V = (P - C0) @ R
        if (V[:, 2] > 0.05).all():
            cv2.polylines(img, [np.int32(V[:, :2] / V[:, 2:] * CAL["front"]["f"] + [cx, cy])], True, color, 3, cv2.LINE_AA)

    def show():
        ax = brain.aux
        for k, v in views.items():
            im = cams[k].fresh(1.0)
            im = np.full((480, 640, 3), 14, np.uint8) if im is None else im.copy()
            if k == "front" and ax is not None:
                outline(im, ax[5] / 10 + 0.245, ax[6] / 10 - 0.055, math.atan2(ax[8], ax[7]) / 4, TRAY_SEE, TRAY_SEE, TABLE_Z + TRAY_SEE_H, (70, 220, 220))
                outline(im, ax[0] / 10 + 0.24, ax[1] / 10 + 0.03, math.atan2(ax[4], ax[3]) / 2, BOX[0], BOX[1], ax[2] / 10 + 0.03 + BOX[2] / 2, (255, 138, 61))
            v.photo = ImageTk.PhotoImage(Image.fromarray(cv2.resize(im, (VW, VH), interpolation=cv2.INTER_AREA)))
            v.configure(image=v.photo)
        on, idle = arm.bus is not None, arm.mode == "idle"
        seen = all(c.fresh() is not None for c in cams.values())
        dark = [n for k, n in (("front", "front"), ("wrist", "wrist")) if cams[k].dark()]
        for (b, color), ok in ((b_link, idle), (b_go, on and idle and seen and not dark), (b_stop, on and not idle), (b_home, on and idle), (b_free, on and arm.torque and idle)):
            b.configure(state="normal" if ok else "disabled", fg_color=color if ok else "#20242c")
        b_link[0].configure(text="Disconnect" if on else "Connect arm")
        msg = arm.error or brain.error or ("" if seen else "Waiting for the cameras...") or (f"Too dark: {' and '.join(dark)} camera. Turn on the light or uncover the lens" if dark else "") or (arm.note if on else "Not connected. Check that the outlines match the box and the tray")
        state.configure(text=msg, text_color=RED if arm.error or brain.error else GREEN if arm.mode == "policy" or "Done" in msg else TEXT)
        pos, goal = arm.pos, arm.goal
        for i, (c1, c2) in enumerate(cells):
            c1.configure(text="–" if pos is None else f"{pos[i]:.1f}")
            c2.configure(text="–" if goal is None else f"{goal[i]:.1f}")
        if ax is not None:
            info.configure(text=f"Box x {ax[0] * 10 + 24:.1f}  y {ax[1] * 10 + 3:.1f} cm  |  Tray x {ax[5] * 10 + 24.5:.1f}  y {ax[6] * 10 - 5.5:.1f} cm\n"
                                f"Held {np.clip(ax[9], 0, 1):.0%}  |  Placed {np.clip(ax[10], 0, 1):.0%}  |  {brain.ms:.0f} ms")
        root.after(50, show)

    def close():
        if arm.torque and not a.sim and arm.mode == "idle" and arm.pos is not None and np.abs(arm.pos - REAL_HOME)[:5].max() > 25:
            arm.error = "The arm is raised and would drop. Press 'Move home' first, or support it and press 'Torque off'"
            return
        if arm.mode != "idle":
            arm.estop.set()
            return
        arm.halt.set()
        arm.join(2)
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", close)
    root.bind("<Escape>", lambda _: arm.estop.set())
    signal.signal(signal.SIGINT, lambda *_: close())
    for t in (arm, brain, *cams.values()):
        t.start()
    cmd_real.ui = dict(root=root, arm=arm, brain=brain, cams=cams, start=start, link=link)      # for tests
    hook = getattr(cmd_real, "hook", None)
    if hook:
        hook(cmd_real.ui)
    root.after(50, show)
    root.mainloop()
    arm.halt.set()
    arm.join(2)
    sys.stdout.flush()
    os._exit(0)                                             # camera threads are still reading; a hard exit is the cleanest


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "assets":
        build_assets()
    elif cmd == "teacher":
        cmd_teacher(sys.argv[2:])
    elif cmd == "student":
        cmd_student(sys.argv[2:])
    elif cmd in ("play", "eval"):
        cmd_play(sys.argv[2:], cmd == "eval")
    elif cmd == "check":                                    # pose error on real photos
        net = Student().to("cuda").eval()
        net.load_state_dict(torch.load(sys.argv[2] if len(sys.argv) > 2 else RUNS / "student.pt", map_location="cuda", weights_only=True)["net"])
        real_check(net, "cuda", True)
    elif cmd == "real":
        cmd_real(sys.argv[2:])
    else:
        print(__doc__)
