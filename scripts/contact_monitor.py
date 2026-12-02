"""Session-layer contact parameters and observed arm/table or arm/arm contacts."""

import omni.physx
from pxr import PhysicsSchemaTools, PhysxSchema, Usd, UsdPhysics, UsdShade


def filter_welded_neighbors(root):
    """Extend PhysX direct-neighbor exclusions through fixed flange joints.

    link6 and gripper_base form one rigid assembly. Its flange touches link5
    by construction. Keep collision response on both jaws and all non-neighbors.
    """
    groups = {}
    edges = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        a, b = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not a or not b:
            continue
        a, b = a[0], b[0]
        groups.setdefault(a, {a})
        groups.setdefault(b, {b})
        if prim.IsA(UsdPhysics.FixedJoint):
            merged = groups[a] | groups[b]
            for member in merged:
                groups[member] = merged
        else:
            edges.append((a, b))
    stage = root.GetStage()
    for a, b in edges:
        for left in groups[a]:
            for right in groups[b]:
                if (left, right) != (a, b):
                    api = UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(left))
                    api.CreateFilteredPairsRel().AddTarget(right)


class ContactMonitor:
    def __init__(self, stage, paths):
        self.paths = paths
        self.alarms = 0
        self.pad_contacts = 0
        self.last_pair = []
        material = UsdShade.Material.Define(stage, "/World/TeleopMaterials/FingerContact")
        friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        friction.CreateStaticFrictionAttr(1.3)
        friction.CreateDynamicFrictionAttr(1.2)
        friction.CreateRestitutionAttr(0.0)
        for path in paths:
            filter_welded_neighbors(stage.GetPrimAtPath(path))
            for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
                if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                    art = PhysxSchema.PhysxArticulationAPI.Apply(prim)
                    art.CreateSolverPositionIterationCountAttr(32)
                    art.CreateSolverVelocityIterationCountAttr(8)
                    art.CreateEnabledSelfCollisionsAttr(True)
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    collider = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                    collider.CreateContactOffsetAttr(0.001)
                    collider.CreateRestOffsetAttr(0.0)
                    if any(f"/link{i}/" in str(prim.GetPath()) for i in (7, 8)):
                        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                            material,
                            bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                            materialPurpose="physics",
                        )
        self.sub = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self.observe)

    def observe(self, headers, data):
        for h in headers:
            if not h.num_contact_data:
                continue
            pair = [str(PhysicsSchemaTools.intToSdfPath(path)) for path in (h.collider0, h.collider1)]
            arms = [any(p.startswith(root + "/") for root in self.paths) for p in pair]
            same_gripper = any(all(p.startswith(root + "/") for p in pair) for root in self.paths)
            if same_gripper and {p.split("/")[3] for p in pair} == {"link7", "link8"}:
                self.pad_contacts += 1  # Opposing jaw contact at zero opening.
                continue
            if all(arms) or (any(arms) and any("/WorkTable/" in p for p in pair)):
                self.alarms += 1
                self.last_pair = pair
