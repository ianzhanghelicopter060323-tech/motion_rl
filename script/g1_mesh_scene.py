"""Export the original USD visual meshes and recorded G1 link poses."""

import numpy as np


def mesh_color(mesh):
    from pxr import UsdShade

    material, _ = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()
    if material:
        for source in material.GetPrim().GetChildren():
            shader = UsdShade.Shader(source)
            for name in ("diffuse_color_constant", "diffuseColor", "base_color"):
                value = shader.GetInput(name).Get()
                if value is not None and len(value) == 3:
                    return tuple(value)
    display = mesh.GetDisplayColorAttr().Get()
    return tuple(display[0]) if display else (0.58, 0.61, 0.65)


def collect_meshes(env):
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics

    robot = env.unwrapped.scene["robot"]
    body_ids = {name: i for i, name in enumerate(robot.body_names)}
    root = omni.usd.get_context().get_stage().GetPrimAtPath("/World/envs/env_0/Robot")
    cache = UsdGeom.XformCache()
    vertices, colors, faces, links = [], [], [], []
    count = 0
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        image = UsdGeom.Imageable(prim)
        if image.ComputeVisibility() == UsdGeom.Tokens.invisible or image.ComputePurpose() == UsdGeom.Tokens.guide:
            continue
        owner = prim
        excluded = False
        while owner and owner != root and owner.GetName() not in body_ids:
            if owner.HasAPI(UsdPhysics.CollisionAPI) or owner.GetName().lower() in ("collisions", "collision"):
                excluded = True
                break
            owner = owner.GetParent()
        if excluded or not owner or owner == root:
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        sizes = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not points or not sizes or not indices:
            continue
        offset = cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(owner).GetInverse()
        points = np.array([offset.Transform(point) for point in points], dtype=np.float32)
        start = 0
        reverse = (offset.GetDeterminant() < 0) != (mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded)
        for size in sizes:
            face = indices[start:start + size]
            for i in range(1, size - 1):
                tri = (face[0], face[i], face[i + 1])
                faces.append(tuple(count + j for j in (tri[::-1] if reverse else tri)))
            start += size
        vertices.extend(points)
        colors.extend([mesh_color(mesh)] * len(points))
        links.extend([body_ids[owner.GetName()]] * len(points))
        count += len(points)
    if not faces:
        raise RuntimeError("No visual meshes found for the G1 articulation")
    print(f"Exporting {len(faces)} triangles across {len(set(links))} G1 links", flush=True)
    return dict(vertices=np.asarray(vertices, dtype=np.float32), colors=np.asarray(colors, dtype=np.float32),
                faces=np.asarray(faces, dtype=np.uint32), links=np.asarray(links, dtype=np.int32))
