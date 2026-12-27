// Offscreen 3D viewport shaders: lit surface with scalar-field colormaps,
// boundary highlighting, slice-plane shading and a clip plane.

struct SurfaceUniforms {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    light_dir: vec4<f32>,
    clip_plane: vec4<f32>, // xyz = normal toward camera side, w = plane offset
    flags: vec4<f32>,      // x clip_enabled, y selected_boundary, z contour_mode, w highlight_strength
    range: vec4<f32>,      // x vmin, y vmax, z colormap (0 viridis, 1 rainbow, 2 jet)
    misc: vec4<f32>,
};

@group(0) @binding(0) var<uniform> su: SurfaceUniforms;

struct SurfaceIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) scalar: f32,
    @location(4) boundary_id: f32,
};

struct SurfaceOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) scalar: f32,
    @location(4) boundary_id: f32,
};

// Fullscreen background gradient: su.misc.rgb = viewport base colour,
// su.misc.a = 1 for the dark theme. Drawn before any geometry so the mesh
// floats on a soft studio-style backdrop instead of a flat clear colour.
struct BgOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bg(@builtin(vertex_index) idx: u32) -> BgOut {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    let p = corners[idx];
    var o: BgOut;
    o.clip_pos = vec4<f32>(p, 0.0, 1.0);
    o.uv = p * 0.5 + 0.5;
    return o;
}

@fragment
fn fs_bg(vin: BgOut) -> @location(0) vec4<f32> {
    // su.misc.rgb is the real COMSOL light Graphics bottom colour #E7F3FF
    // (light theme) or the dark backdrop base. In wgpu NDC uv.y = 1 is the
    // top of the viewport.
    let base = su.misc.rgb;
    let dark = su.misc.a;
    let v = clamp(vin.uv.y, 0.0, 1.0);
    let top = select(base * vec3<f32>(1.069, 1.028, 1.0), base * 1.24, dark > 0.5);
    let bottom = select(base, base * 0.78, dark > 0.5);
    var col = mix(bottom, top, smoothstep(0.0, 1.0, v));
    // Soft upper-centre glow keeps the dark model area airy; the light theme
    // uses COMSOL's flat #F7FAFF -> #E7F3FF gradient.
    let d = distance(vin.uv, vec2<f32>(0.46, 0.42));
    let glow = exp(-d * d * 4.2) * select(0.0, 0.085, dark > 0.5);
    col = col + vec3<f32>(glow) * select(vec3<f32>(0.55, 0.72, 1.0), vec3<f32>(0.30, 0.52, 0.95), dark > 0.5);
    // Gentle vignette toward the viewport corners (dark theme only).
    let vd = distance(vin.uv, vec2<f32>(0.5, 0.5));
    col = col * (1.0 - smoothstep(0.45, 0.98, vd) * select(0.0, 0.30, dark > 0.5));
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@vertex
fn vs_surface(vin: SurfaceIn) -> SurfaceOut {
    var o: SurfaceOut;
    o.clip_pos = su.view_proj * vec4<f32>(vin.pos, 1.0);
    o.world_pos = vin.pos;
    o.normal = vin.normal;
    o.color = vin.color;
    o.scalar = vin.scalar;
    o.boundary_id = vin.boundary_id;
    return o;
}

// Real COMSOL colortable samples (33 uniform stops, t = i/32): keep in sync
// with VIRIDIS_STOPS / RAINBOW_STOPS in results.rs.
// - data/colortables/Viridis.txt (256 uniform RGB rows)
// - data/colortables/Rainbow.txt (43 RGB rows, 4th column = interval weight)
const VIRIDIS_MAP = array<vec3<f32>, 33>(
    vec3<f32>(0.26700, 0.00487, 0.32942),
    vec3<f32>(0.27699, 0.05015, 0.37554),
    vec3<f32>(0.28230, 0.09462, 0.41702),
    vec3<f32>(0.28290, 0.13545, 0.45303),
    vec3<f32>(0.27892, 0.17488, 0.48297),
    vec3<f32>(0.27079, 0.21332, 0.50664),
    vec3<f32>(0.25927, 0.25067, 0.52438),
    vec3<f32>(0.24537, 0.28670, 0.53697),
    vec3<f32>(0.23022, 0.32130, 0.54549),
    vec3<f32>(0.21484, 0.35447, 0.55103),
    vec3<f32>(0.20000, 0.38638, 0.55453),
    vec3<f32>(0.18613, 0.41726, 0.55668),
    vec3<f32>(0.17330, 0.44739, 0.55785),
    vec3<f32>(0.16127, 0.47704, 0.55813),
    vec3<f32>(0.14967, 0.50644, 0.55733),
    vec3<f32>(0.13842, 0.53577, 0.55509),
    vec3<f32>(0.12815, 0.56511, 0.55089),
    vec3<f32>(0.12087, 0.59447, 0.54416),
    vec3<f32>(0.12032, 0.62377, 0.53431),
    vec3<f32>(0.13096, 0.65286, 0.52082),
    vec3<f32>(0.15538, 0.68154, 0.50324),
    vec3<f32>(0.19297, 0.70956, 0.48123),
    vec3<f32>(0.24147, 0.73663, 0.45454),
    vec3<f32>(0.29864, 0.76244, 0.42302),
    vec3<f32>(0.36286, 0.78670, 0.38659),
    vec3<f32>(0.43299, 0.80906, 0.34527),
    vec3<f32>(0.50809, 0.82923, 0.29922),
    vec3<f32>(0.58727, 0.84698, 0.24887),
    vec3<f32>(0.66936, 0.86222, 0.19544),
    vec3<f32>(0.75287, 0.87509, 0.14265),
    vec3<f32>(0.83591, 0.88611, 0.10246),
    vec3<f32>(0.91655, 0.89613, 0.10082),
    vec3<f32>(0.99325, 0.90616, 0.14394),
);
const RAINBOW_MAP = array<vec3<f32>, 33>(
    vec3<f32>(0.10010, 0.09980, 0.50040),
    vec3<f32>(0.12489, 0.12540, 0.62440),
    vec3<f32>(0.14928, 0.15213, 0.74648),
    vec3<f32>(0.16966, 0.19093, 0.84841),
    vec3<f32>(0.18481, 0.24563, 0.92404),
    vec3<f32>(0.19460, 0.31610, 0.97313),
    vec3<f32>(0.19928, 0.40216, 0.99632),
    vec3<f32>(0.19984, 0.50042, 0.99924),
    vec3<f32>(0.19988, 0.60016, 0.99977),
    vec3<f32>(0.20023, 0.69958, 0.99943),
    vec3<f32>(0.20191, 0.79716, 0.99645),
    vec3<f32>(0.21496, 0.87864, 0.97335),
    vec3<f32>(0.24348, 0.93935, 0.92415),
    vec3<f32>(0.28938, 0.97853, 0.84824),
    vec3<f32>(0.35322, 0.99704, 0.74640),
    vec3<f32>(0.43237, 0.99995, 0.62508),
    vec3<f32>(0.51981, 1.00000, 0.50000),
    vec3<f32>(0.61299, 1.00000, 0.37492),
    vec3<f32>(0.70827, 0.99678, 0.25328),
    vec3<f32>(0.79110, 0.97364, 0.15140),
    vec3<f32>(0.85392, 0.92384, 0.07630),
    vec3<f32>(0.89618, 0.84806, 0.02706),
    vec3<f32>(0.91669, 0.74640, 0.00375),
    vec3<f32>(0.91952, 0.62450, 0.00064),
    vec3<f32>(0.91995, 0.49984, 0.00029),
    vec3<f32>(0.92005, 0.37532, 0.00000),
    vec3<f32>(0.91662, 0.25374, 0.00000),
    vec3<f32>(0.89540, 0.15187, 0.00000),
    vec3<f32>(0.85018, 0.07594, 0.00000),
    vec3<f32>(0.78062, 0.02667, 0.00000),
    vec3<f32>(0.68685, 0.00348, 0.00000),
    vec3<f32>(0.57451, 0.00075, 0.00000),
    vec3<f32>(0.46040, 0.00000, 0.00000),
);

fn colormap(t: f32, kind: f32) -> vec3<f32> {
    let tt = clamp(t, 0.0, 1.0);
    if (kind < 1.5) {
        var m: array<vec3<f32>, 33> = VIRIDIS_MAP;
        if (kind > 0.5) {
            m = RAINBOW_MAP;
        }
        let x = tt * 32.0;
        let i = min(u32(floor(x)), 31u);
        let f = x - f32(i);
        return mix(m[i], m[i + 1u], f);
    }
    // Jet is not part of COMSOL data/colortables: classic six-stop jet.
    let c0 = vec3<f32>(0.0, 0.0, 0.5);
    let c1 = vec3<f32>(0.0, 0.0, 1.0);
    let c2 = vec3<f32>(0.0, 1.0, 1.0);
    let c3 = vec3<f32>(1.0, 1.0, 0.0);
    let c4 = vec3<f32>(1.0, 0.0, 0.0);
    let c5 = vec3<f32>(0.5, 0.0, 0.0);
    let x = tt * 5.0;
    if (x < 1.0) { return mix(c0, c1, x); }
    if (x < 2.0) { return mix(c1, c2, x - 1.0); }
    if (x < 3.0) { return mix(c2, c3, x - 2.0); }
    if (x < 4.0) { return mix(c3, c4, x - 3.0); }
    return mix(c4, c5, x - 4.0);
}

@fragment
fn fs_surface(vin: SurfaceOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let is_slice = vin.boundary_id < -1.5;
    if (su.flags.x > 0.5 && !is_slice) {
        if (dot(vin.world_pos, su.clip_plane.xyz) > su.clip_plane.w) {
            discard;
        }
    }
    var base = vin.color;
    if (su.flags.z > 0.5) {
        let denom = max(su.range.y - su.range.x, 1e-12);
        let t = clamp((vin.scalar - su.range.x) / denom, 0.0, 1.0);
        base = colormap(t, su.range.z);
    }
    let selected = su.flags.y;
    let highlight = su.flags.w;
    if (highlight > 0.001 && vin.boundary_id > 0.5 && abs(vin.boundary_id - selected) < 0.5) {
        base = mix(base, vec3<f32>(1.0, 0.61, 0.12), highlight);
    }
    var n = normalize(vin.normal);
    if (is_slice && !front_facing) {
        n = -n;
    }
    let l = normalize(su.light_dir.xyz);
    let v = normalize(su.camera_pos.xyz - vin.world_pos);
    let h = normalize(l + v);
    let base_lin = pow(max(base, vec3<f32>(0.0)), vec3<f32>(2.2));
    let ambient = select(0.44, 0.82, is_slice);
    let diffuse = select(0.60, 0.22, is_slice);
    let ndl = max(dot(n, l), 0.0);
    var lit = base_lin * (ambient + diffuse * ndl);
    let fill_dir = normalize(vec3<f32>(-l.x, -l.y, 0.35));
    lit = lit + base_lin * 0.16 * max(dot(n, fill_dir), 0.0);
    let spec = pow(max(dot(n, h), 0.0), 48.0) * select(0.22, 0.03, is_slice);
    lit = lit + vec3<f32>(spec);
    let out_col = pow(max(lit, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
    return vec4<f32>(out_col, 1.0);
}

struct LineUniforms {
    view_proj: mat4x4<f32>,
    clip_plane: vec4<f32>,
    flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> lu: LineUniforms;

struct LineIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_line(vin: LineIn) -> LineOut {
    var o: LineOut;
    o.clip_pos = lu.view_proj * vec4<f32>(vin.pos, 1.0);
    o.world_pos = vin.pos;
    o.color = vin.color;
    return o;
}

struct LineFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fs_line(vin: LineOut) -> LineFragOut {
    if (lu.flags.x > 0.5) {
        if (dot(vin.world_pos, lu.clip_plane.xyz) > lu.clip_plane.w) {
            discard;
        }
    }
    var out: LineFragOut;
    let ndc_depth = vin.clip_pos.z / vin.clip_pos.w;
    // Pull wireframe lines slightly toward the camera to avoid z-fighting with
    // the surface triangles whose edges they trace.
    out.depth = clamp(ndc_depth - 0.0011, 0.0, 1.0);
    out.color = vin.color;
    return out;
}
