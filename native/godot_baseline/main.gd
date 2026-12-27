extends Node
# Sponza in Godot 4 with its own real-time bounced light, timed by the engine's own GPU timer.
# Run (see README.md):
#   Godot_v4.8-stable_win64_console.exe --path native/godot_baseline -- --sponza=<abs path to Sponza.gltf> --out=<abs dir>

var args := {}
var sv: SubViewport
var world: Node3D
var cam: Camera3D
var env: Environment
var voxel: VoxelGI
var lanterns: Array = []
var slabs: Array = []
var t := 1.3
var animate := true
var tri_count := 0
var scene_aabb := AABB()

const VIEWS := {
	"courtyard": {"pos": Vector3(-7.8, 1.85, -0.25), "yaw": 0.0, "pitch": 0.10},
	"colonnade": {"pos": Vector3(-8.2, 1.85, 3.25), "yaw": -0.04, "pitch": 0.04},
}
const LAN_COL := [Color(1.0, 0.52, 0.145), Color(0.145, 0.75, 1.0), Color(1.0, 0.205, 0.386)]

func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		var kv := a.trim_prefix("--").split("=", true, 1)
		args[kv[0]] = kv[1] if kv.size() > 1 else "1"
	run()

func _process(_dt: float) -> void:
	if not animate or lanterns.is_empty():
		return
	t += 1.0 / 60.0
	lanterns[0].position = Vector3(sin(t * 0.55) * 5.2, 2.05 + 0.25 * sin(t * 1.4), 3.25)
	lanterns[1].position = Vector3(cos(t * 0.48) * 5.2, 2.05 + 0.25 * cos(t * 1.2), -3.75)
	lanterns[2].position = Vector3(sin(t * 0.38) * 4.5, 5.55 + 0.25 * sin(t * 1.1), -3.45)
	for i in slabs.size():
		var ph := t * 0.5 + float(i) * 0.9
		slabs[i].position = Vector3(-3.0 + float(i) * 1.0 + 0.8 * sin(ph), 1.6 + 0.6 * sin(ph * 1.3), -0.3 + 2.2 * sin(ph * 0.7 + float(i)))
		slabs[i].rotation = Vector3(0.0, ph, 0.2 * sin(ph))

func walk(n: Node) -> void:
	if n is MeshInstance3D:
		var mi := n as MeshInstance3D
		mi.gi_mode = GeometryInstance3D.GI_MODE_STATIC
		var bb: AABB = mi.global_transform * mi.get_aabb()
		scene_aabb = bb if tri_count == 0 else scene_aabb.merge(bb)
		var m := mi.mesh
		for s in m.get_surface_count():
			var arr := m.surface_get_arrays(s)
			var idx = arr[Mesh.ARRAY_INDEX]
			tri_count += (idx.size() if idx != null else arr[Mesh.ARRAY_VERTEX].size()) / 3
			# Our pages shade base colour only (the normal and metal-roughness maps are not on disk, and a glTF
			# material without its map defaults to fully metallic). Make every surface plain diffuse, as ours are.
			var mat := m.surface_get_material(s)
			if mat is BaseMaterial3D:
				mat.metallic = 0.0; mat.metallic_texture = null
				mat.roughness = 1.0; mat.roughness_texture = null
				mat.normal_enabled = false
	for c in n.get_children():
		walk(c)

func set_view(name: String) -> void:
	var v: Dictionary = VIEWS[name]
	var cp := cos(v.pitch); var sp := sin(v.pitch)
	var fwd := Vector3(cp * cos(v.yaw), sp, cp * sin(v.yaw))
	cam.look_at_from_position(v.pos, v.pos + fwd, Vector3.UP)

func frames(n: int) -> void:
	for i in n:
		await get_tree().process_frame

func measure(n: int) -> Dictionary:
	var rid := sv.get_viewport_rid()
	var g: Array = []
	for i in n:
		await get_tree().process_frame
		g.append(RenderingServer.viewport_get_measured_render_time_gpu(rid))
	g.sort()
	return {"median": g[n / 2], "p10": g[n / 10], "p90": g[n * 9 / 10]}

func run() -> void:
	var out_dir: String = args.get("out", "user://")
	var n_frames := int(args.get("frames", "120"))
	sv = SubViewport.new()
	sv.size = Vector2i(1280, 800)
	sv.own_world_3d = true
	sv.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	sv.msaa_3d = Viewport.MSAA_DISABLED
	sv.screen_space_aa = Viewport.SCREEN_SPACE_AA_DISABLED
	sv.use_taa = false
	add_child(sv)
	var layer := CanvasLayer.new(); add_child(layer)
	var tr := TextureRect.new()
	tr.texture = sv.get_texture()
	tr.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
	tr.stretch_mode = TextureRect.STRETCH_KEEP_ASPECT_CENTERED
	tr.set_anchors_preset(Control.PRESET_FULL_RECT)
	layer.add_child(tr)
	world = Node3D.new(); sv.add_child(world)

	var doc := GLTFDocument.new(); var st := GLTFState.new()
	var t0 := Time.get_ticks_msec()
	var err := doc.append_from_file(args["sponza"], st)
	if err != OK:
		push_error("glTF load failed: %d" % err); get_tree().quit(1); return
	var scene := doc.generate_scene(st)
	world.add_child(scene)
	walk(scene)
	var load_ms := Time.get_ticks_msec() - t0

	env = Environment.new()
	env.background_mode = Environment.BG_SKY
	var sky := Sky.new(); sky.sky_material = ProceduralSkyMaterial.new(); env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.tonemap_exposure = 1.6
	var we := WorldEnvironment.new(); we.environment = env; world.add_child(we)

	var el := deg_to_rad(62.0); var az := deg_to_rad(28.0)
	var to_sun := Vector3(cos(el) * sin(az), sin(el), cos(el) * cos(az))
	var sun := DirectionalLight3D.new()
	sun.light_color = Color(1.0, 0.91, 0.76); sun.light_energy = 3.0
	sun.shadow_enabled = true
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL   # one shadow map, as on our pages
	sun.directional_shadow_max_distance = 45.0
	world.add_child(sun)
	sun.look_at_from_position(Vector3.ZERO, -to_sun, Vector3.UP)
	RenderingServer.directional_shadow_atlas_set_size(2048, true)

	for i in 3:
		var l := OmniLight3D.new()
		l.light_color = LAN_COL[i]; l.light_energy = 4.0; l.omni_range = 9.0; l.shadow_enabled = true
		world.add_child(l); lanterns.append(l)
	var box := BoxMesh.new(); box.size = Vector3(0.9, 1.5, 0.12)
	for i in 12:
		var mi := MeshInstance3D.new(); mi.mesh = box
		var mat := StandardMaterial3D.new(); mat.albedo_color = Color.from_hsv(float(i) / 12.0, 0.75, 0.9); mi.material_override = mat
		mi.gi_mode = GeometryInstance3D.GI_MODE_DYNAMIC
		world.add_child(mi); slabs.append(mi)

	cam = Camera3D.new(); cam.fov = rad_to_deg(1.02); cam.near = 0.05; cam.far = 200.0
	world.add_child(cam); cam.current = true
	set_view("courtyard")

	voxel = VoxelGI.new()
	voxel.size = scene_aabb.size * 1.02
	voxel.position = scene_aabb.get_center()
	voxel.visible = false
	world.add_child(voxel)

	RenderingServer.viewport_set_measure_render_time(sv.get_viewport_rid(), true)
	var res := {
		"engine": Engine.get_version_info()["string"],
		"driver": RenderingServer.get_current_rendering_driver_name(),
		"method": RenderingServer.get_current_rendering_method(),
		"adapter": RenderingServer.get_video_adapter_name(),
		"triangles": tri_count, "loadMs": load_ms, "framesPerRow": n_frames,
		"aabbSize": [scene_aabb.size.x, scene_aabb.size.y, scene_aabb.size.z],
		"sdfgi": {"cascades": env.sdfgi_cascades, "minCell": env.sdfgi_min_cell_size, "maxDistance": env.sdfgi_max_distance,
			"probeRayCount": ProjectSettings.get_setting("rendering/global_illumination/sdfgi/probe_ray_count"),
			"framesToConverge": ProjectSettings.get_setting("rendering/global_illumination/sdfgi/frames_to_converge"),
			"framesToUpdateLights": ProjectSettings.get_setting("rendering/global_illumination/sdfgi/frames_to_update_lights")},
		"voxelGiQuality": ProjectSettings.get_setting("rendering/global_illumination/voxel_gi/quality"),
		"rows": [], "voxelBake": {},
	}

	var configs := ["none", "sdfgi", "sdfgi_half", "voxelgi128", "voxelgi128_half", "voxelgi256", "voxelgi256_half"]
	if args.has("configs"):
		configs = Array(args["configs"].split(","))
	for cfg in configs:
		env.sdfgi_enabled = cfg.begins_with("sdfgi")
		RenderingServer.gi_set_use_half_resolution(cfg.ends_with("_half"))
		if cfg.begins_with("voxelgi"):
			var sub := VoxelGI.SUBDIV_256 if cfg.contains("256") else VoxelGI.SUBDIV_128
			var key := "256" if cfg.contains("256") else "128"
			if voxel.subdiv != sub or voxel.data == null:
				voxel.subdiv = sub
				animate = false
				var runs: Array = []
				for k in 3:                       # bake three times: the cost of any change to fixed geometry
					var b0 := Time.get_ticks_usec()
					voxel.bake(world)
					runs.append((Time.get_ticks_usec() - b0) / 1000.0)
				res["voxelBake"][key] = {"bakeMs": runs}
				animate = true
			voxel.visible = true
		else:
			voxel.visible = false
		for size in [Vector2i(1280, 800), Vector2i(1920, 1080)]:
			sv.size = size
			for view in ["courtyard", "colonnade"]:
				set_view(view)
				for moving in [true, false]:
					animate = moving
					await frames(90)
					var m := await measure(n_frames)
					res["rows"].append({"config": cfg, "w": size.x, "h": size.y, "view": view, "moving": moving,
						"gpuMs": m.median, "p10": m.p10, "p90": m.p90})
					print("%-16s %dx%d %-10s moving=%s  %.3f ms (p10 %.3f, p90 %.3f)" % [cfg, size.x, size.y, view, moving, m.median, m.p10, m.p90])
					if size.x == 1280 and not moving:
						sv.get_texture().get_image().save_png(out_dir.path_join("godot-%s-%s.png" % [cfg, view]))
	animate = true
	var f := FileAccess.open(out_dir.path_join("RESULTS.json"), FileAccess.WRITE)
	f.store_string(JSON.stringify(res, "  "))
	f.close()
	print("done")
	get_tree().quit()
