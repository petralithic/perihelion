# SPDX-License-Identifier: GPL-3.0-or-later
"""Round-trip a Perihelion mesh dump (.glb) through Blender.

    blender -b -P tools/blender/roundtrip.py -- INPUT.glb OUTPUT.glb [--edit-test]

Imports the dump without merging vertices, keeps the mesh extras (key, layout, semantics)
as a custom property, makes sure every raw `_ATTR<n>` column is a per-vertex attribute, and
exports a .glb with the extras and the `_ATTR<n>` attributes. `--edit-test` moves vertex 0
by +0.25 on glTF x so the pipeline can be checked end to end.

For hand edits, run it without OUTPUT's export (open the imported file in the Blender UI
instead) or import with the same settings; see crates/mesh/README.md.
"""

import json
import struct
import sys

import bpy

EDIT_OFFSET = 0.25


def read_glb(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"glTF":
        raise SystemExit(f"{path}: not a .glb")
    at, doc, bin_ = 12, None, b""
    while at + 8 <= len(data):
        n, kind = struct.unpack_from("<I4s", data, at)
        body = data[at + 8 : at + 8 + n]
        if kind == b"JSON":
            doc = json.loads(body)
        elif kind == b"BIN\0":
            bin_ = body
        at += 8 + n
    return doc, bin_


def raw_columns(doc, bin_):
    """`_ATTR<n>` float VEC4 columns of the first primitive, as written by crates/mesh."""
    prim = doc["meshes"][0]["primitives"][0]
    cols = {}
    for name, i in prim["attributes"].items():
        if not name.startswith("_ATTR"):
            continue
        acc = doc["accessors"][i]
        if acc["componentType"] != 5126 or acc["type"] != "VEC4":
            raise SystemExit(f"{name}: expected float VEC4")
        view = doc["bufferViews"][acc["bufferView"]]
        off = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = view.get("byteStride", 16)
        cols[name] = [
            struct.unpack_from("<4f", bin_, off + v * stride) for v in range(acc["count"])
        ]
    return cols


def strip_none(v):
    if isinstance(v, dict):
        return {k: strip_none(x) for k, x in v.items() if x is not None}
    if isinstance(v, list):
        return [strip_none(x) for x in v if x is not None]
    return v


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    edit = "--edit-test" in argv
    paths = [a for a in argv if not a.startswith("--")]
    if len(paths) != 2:
        raise SystemExit("usage: blender -b -P roundtrip.py -- INPUT.glb OUTPUT.glb [--edit-test]")
    src, dst = paths
    doc, bin_ = read_glb(src)
    extras = doc["meshes"][0].get("extras", {}).get("perihelion_mesh")
    if extras is None:
        raise SystemExit(f"{src}: no perihelion_mesh extras, not a dump")
    cols = raw_columns(doc, bin_)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src, merge_vertices=False)
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if len(objs) != 1:
        raise SystemExit(f"expected one mesh object, got {len(objs)}")
    obj = objs[0]
    me = obj.data
    n = len(me.vertices)
    for name, col in cols.items():
        if len(col) != n:
            raise SystemExit(f"{name}: {len(col)} values for {n} vertices (merged on import?)")
        if name in me.attributes:
            me.attributes.remove(me.attributes[name])
        a = me.attributes.new(name=name, type="FLOAT_COLOR", domain="POINT")
        a.data.foreach_set("color", [x for v in col for x in v])
    # The extras as a JSON string too, so nulls and the exact form survive the UI.
    me["perihelion_mesh"] = strip_none(extras)
    me["perihelion_mesh_json"] = json.dumps(extras)

    if edit:
        # glTF x is Blender x (the importer swaps y and z only).
        me.vertices[0].co.x += EDIT_OFFSET
        me.update()

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(
        filepath=dst,
        export_format="GLB",
        use_selection=True,
        export_extras=True,
        export_attributes=True,
        export_normals=True,
        export_texcoords=True,
        export_yup=True,
        export_apply=False,
        export_materials="NONE",
    )
    fix_output(dst, extras)


def fix_output(path, extras):
    """Put the exact extras back on the mesh and check the `_ATTR<n>` columns are there."""
    doc, bin_ = read_glb(path)
    me = doc["meshes"][0]
    e = me.get("extras") or {}
    e.pop("perihelion_mesh_json", None)
    e["perihelion_mesh"] = extras
    me["extras"] = e
    names = set()
    for p in me["primitives"]:
        names |= {k for k in p["attributes"] if k.startswith("_ATTR")}
    want = {f"_ATTR{a}" for a in extras.get("layout", [])}
    missing = want - names
    if missing:
        print(f"warning: export lacks {sorted(missing)}; only position/normal/uv/colour "
              "registers can be rebuilt without them", file=sys.stderr)
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    bin_ += b"\0" * (-len(bin_) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<I4s", len(js), b"JSON") + js)
        f.write(struct.pack("<I4s", len(bin_), b"BIN\0") + bin_)
    print(f"wrote {path}: {sum(1 for _ in me['primitives'])} primitive(s), "
          f"{len(names)} raw attribute(s)")


main()
