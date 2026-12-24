# perihelion-mesh

Mesh keys, dumps, packs and smoothing for the RSX backend hook.

## Editing a dumped mesh in Blender

1. **Dump.** Run the game with the mesh dump on. Each mesh is `<key>.glb` in the dump folder, with POSITION, NORMAL, `TEXCOORD_0` and `COLOR_0` for viewing, a raw `_ATTR<n>` copy of every attribute register, and `layout` and `semantics` in the mesh extras.
2. **Import and export with the script.** `blender -b -P tools/blender/roundtrip.py -- DUMP/<key>.glb EDIT/<key>.glb` imports without merging vertices, keeps the extras on the mesh and the `_ATTR<n>` columns as per-vertex attributes, and exports a `.glb` with both. Add `--edit-test` to move vertex 0 by +0.25 on x as a pipeline check. For hand edits, open the imported file in Blender, edit, save the `.blend`, and export with the script's settings (glTF binary, custom attributes and extras on, +Y up, no materials), or adapt the script to load the `.blend`.
3. **Edit.** Move vertices, change normals, UVs or vertex colours freely. Adding or deleting vertices works when every other register (bone indices and the like) travels as an `_ATTR<n>` attribute; Blender carries them on new vertices by interpolation, which is wrong for bone indices, so set those by hand on new vertices.
4. **Pack.** Copy the edited `.glb` into the dump (or a copy of it) under its key and run `pack::smooth_dump` over it, or drop it straight into a pack folder.

Reading an edited dump ([`pack::read_dump`]): the registers named in `semantics` take their values from the standard glTF attributes, put back in the register's own format (position w, normal length and w, texture coordinate z and w kept from the raw copy). A value within rounding of the raw copy keeps the raw bits, so an unedited round trip is identical. Every other register comes from its raw `_ATTR<n>`; if it's missing for the vertices (the count changed and it wasn't exported), the error names the register.

Blender may reorder or split vertices on export (a moved vertex tilts its face and Blender re-derives that face's normals), so the mesh key of an edited file differs from the dump's; the pack still finds it by the file name.

Check the pipeline on a test cube:

```sh
S=$(mktemp -d)
MESH_DUMP_OUT=$S/cube.glb cargo test -p perihelion-mesh --lib blender_cube -- --ignored
blender -b -P tools/blender/roundtrip.py -- $S/cube.glb $S/out.glb
blender -b -P tools/blender/roundtrip.py -- $S/cube.glb $S/edit.glb --edit-test
MESH_EDITED=$S/out.glb cargo test -p perihelion-mesh --lib blender_cube -- --ignored
MESH_EDITED=$S/edit.glb MESH_EDIT_TEST=1 cargo test -p perihelion-mesh --lib blender_cube -- --ignored
```
