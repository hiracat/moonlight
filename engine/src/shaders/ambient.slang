struct VertexOutput
{
    float2 uv;
    float4 clip_position : SV_Position;
};

[shader("vertex")]
VertexOutput vertMain(uint index: SV_VertexID)
{
    const float2 positions[3] = { float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0) };
    float2       position = positions[index];
    VertexOutput o;
    o.uv = position * 0.5 + 0.5;
    o.clip_position = float4(position, 0.0, 1.0);
    return o;
}

[[vk::binding(0, 0)]]
Sampler2D u_color;
[[vk::binding(1, 0)]]
Sampler2D u_normals;
[[vk::binding(2, 0)]]
Sampler2D u_position;

[[vk::binding(3, 0)]]
Sampler2D cascade_0;

struct RadianceInfo
{
    float4 start_position; // world space origin of the probe grid
    uint   probe_x_count;
    uint   probe_y_count;
    uint   probe_z_count;
    uint   z_cols;
    uint   xy_cols;
    uint   xy_rows;
    uint   sqrt_ray_count;
    float  probe_spacing;
}
[[vk::binding(0, 1)]]
ConstantBuffer<RadianceInfo> info;

struct DirectionalLight
{
    float4 sun_position;
    float4 sun_color;
    float4 sky_zenith_color;
    float4 sky_horizon_color;
    float  sky_gradient_sharpness;
    float  pad1;
    float  pad2;
    float  pad3;
};

struct LightData
{
    DirectionalLight sky;
    uint             point_light_count;
    uint             _pad0;
    uint             _pad1;
    uint             _pad2;
    float4           point_light_positions[32]; // xyz = pos, w = radius
    float4           point_light_colors[32];    // xyz = color (intensity baked in), w = unused
}
[[vk::binding(1, 1)]]
ConstantBuffer<LightData> lights;

struct Camera
{
    float4x4 view;
    float4x4 proj;
    float4x4 inverse_view;
    float4x4 inverse_proj;
}
[[vk::binding(2, 1)]]
ConstantBuffer<Camera> camera;

float3 easedMix(float3 a, float3 b, float t, float power)
{
    float eased = t < 0.5 ? 0.5 * pow(2.0 * t, power) : 1.0 - 0.5 * pow(2.0 - 2.0 * t, power);
    return lerp(a, b, eased);
}

#define NO_HIT 1e30
#define EPS .00002

/* Sub-texel offset to bilinear interpolation weights */
float[8] trilinear_weights(float3 ratio)
{
    float w[8];
    // go from corner ( -1, -1, -1) with z outermost and x innermost, to (+1,+1,+1)
    w[0] = (1 - ratio.x) * (1 - ratio.y) * (1 - ratio.z);
    w[1] = (ratio.x) * (1 - ratio.y) * (1 - ratio.z);
    w[2] = (1 - ratio.x) * (ratio.y) * (1 - ratio.z);
    w[3] = (ratio.x) * (ratio.y) * (1 - ratio.z);
    w[4] = (1 - ratio.x) * (1 - ratio.y) * (ratio.z);
    w[5] = (ratio.x) * (1 - ratio.y) * (ratio.z);
    w[6] = (1 - ratio.x) * (ratio.y) * (ratio.z);
    w[7] = (ratio.x) * (ratio.y) * (ratio.z);

    return w;
}

void trilinear_samples(float3 dest_center, float3 trilinear_size, out float weights[8], out int3 base_index)
{
    /* Coordinate of the top-left trilinear probe when floored */

    const float3 base_coord = (dest_center / trilinear_size);

    const float3 ratio = fract(base_coord); /* Sub-trilinear probe position */
    weights = trilinear_weights(ratio);
    base_index = int3(floor(base_coord)); /* Top-left trilinear probe coordinate */
}
struct Ray
{
    float3 direction;
    float3 origin;
};
float raySphereIntersect(Ray ray, float3 s0, float sr)
{
    // float a = dot(ray.direction, ray.direction);
    // always 1 if ray.direction is normalized, which it is
    float  a = 1.0;
    float3 s0_r0 = ray.origin - s0;
    float  b = 2.0 * dot(ray.direction, s0_r0);
    float  c = dot(s0_r0, s0_r0) - (sr * sr);
    float  disc = b * b - 4.0 * a * c;
    if (disc < 0.0)
    {
        return NO_HIT;
    }
    float t = (-b - sqrt(disc)) / (2.0 * a);
    return t > 0.0 ? t : NO_HIT;
}

float3 unitVecFrom2d(float x, float y, float range)
{
    float3 v;
    v.x = -1 + 2 * ((x + 0.5) / range);
    v.z = -1 + 2 * ((y + 0.5) / range);
    v.y = 1 - (abs(v.x) + abs(v.z));
    if (v.y < 0)
    {
        float xo = v.x;
        v.x = (1 - abs(v.z)) * sign(xo);
        v.z = (1 - abs(xo)) * sign(v.z);
    }
    return normalize(v);
}

[shader("fragment")]
float4 fragMain(VertexOutput input) : SV_Target
{
    float4 position_with_hit = u_position.Sample(input.uv).rgba;
    float3 normal = u_normals.Sample(input.uv).rgb;
    float3 albedo = u_color.Sample(input.uv).rgb;
    float3 position = position_with_hit.xyz;
    bool   hit_geometry = position_with_hit.a == 0.0 ? false : true;

    float2 ndc = input.uv * 2.0 - 1.0;
    float4 view_pos = mul(camera.inverse_proj, float4(ndc, 1.0, 1.0));
    view_pos /= view_pos.w;
    float3 world_dir = normalize(mul(camera.inverse_view, float4(view_pos.xyz, 0.0)).xyz);
    float3 ray_origin = camera.inverse_view[3].xyz;

    // sky and lights first
    float  closest = NO_HIT;
    float3 color = float3(0.0);
    for (int i = 0; i < lights.point_light_count; i++)
    {
        Ray   r = Ray(world_dir, ray_origin);
        float d = raySphereIntersect(r, lights.point_light_positions[i].xyz, lights.point_light_positions[i].w);
        if (d < closest)
        {
            closest = d;
            color = normalize(lights.point_light_colors[i].xyz);
        }
    }

    float surface_dist = length(position - ray_origin);
    if (surface_dist > closest)
    {
        return float4(color, 1.0);
    }

    float  t = max(world_dir.y, 0.0);
    float3 sky = easedMix(lights.sky.sky_horizon_color.xyz, lights.sky.sky_zenith_color.xyz, t, lights.sky.sky_gradient_sharpness);
    float  sun_dot = dot(world_dir, normalize(lights.sky.sun_position.xyz));
    if (sun_dot > (1.0 - clamp(lights.sky.sun_color.w, 0.0, 1.0) * 0.05))
    {
        sky = lights.sky.sun_color.xyz;
    }
    if (!hit_geometry)
    {
        return float4(1.0, 0.0, 1.0, 1.0);
    }
    // only geometry pixels reach here

    float3 local_pos = position - info.start_position.xyz;
    float3 grid_extent = float3(float(info.probe_x_count - 1) * info.probe_spacing,
                                float(info.probe_y_count - 1) * info.probe_spacing,
                                float(info.probe_z_count - 1) * info.probe_spacing);

    if (any(local_pos < 0.0 || local_pos > grid_extent))
    {
        // outside probe volume, fall back to sky/ambient or just clamp
        return float4(float3(0.3), 1.0); // or whatever fallback
    }
    float weights[8];
    int3  base_index;
    trilinear_samples(local_pos, float3(info.probe_spacing), weights, base_index);

    float3 total_radiance = float3(0.0);
    for (int probe_idx = 0; probe_idx < 8; probe_idx++)
    {
        int  dx = probe_idx & 1;
        int  dy = (probe_idx >> 1) & 1;
        int  dz = (probe_idx >> 2) & 1;
        uint px = uint(clamp(base_index.x + dx, 0, int(info.probe_x_count) - 1));
        uint py = uint(clamp(base_index.y + dy, 0, int(info.probe_y_count) - 1));
        uint pz = uint(clamp(base_index.z + dz, 0, int(info.probe_z_count) - 1));

        uint z_col = pz % info.z_cols;
        uint z_row = pz / info.z_cols;
        uint xy_idx = py * info.probe_x_count + px;
        uint xy_col = xy_idx % info.xy_cols;
        uint xy_row = xy_idx / info.xy_cols;

        float3 probe_radiance = float3(0.0);
        for (uint i = 0; i < info.sqrt_ray_count; i++)
        {
            for (uint j = 0; j < info.sqrt_ray_count; j++)
            {
                uint   texel_x = z_col * (info.xy_cols * info.sqrt_ray_count) + xy_col * info.sqrt_ray_count + i;
                uint   texel_y = z_row * (info.xy_rows * info.sqrt_ray_count) + xy_row * info.sqrt_ray_count + j;
                float4 rad = cascade_0.Load(int3(texel_x, texel_y, 0));
                float3 ray_dir = normalize(unitVecFrom2d(float(i), float(j), float(info.sqrt_ray_count)));
                float  weight = max(0.0, dot(ray_dir, normal));
                probe_radiance += rad.rgb * weight;
            }
        }
        total_radiance += probe_radiance * weights[probe_idx];
    }

    float N = float(info.sqrt_ray_count * info.sqrt_ray_count);
    return float4(albedo * total_radiance * (4.0 / N), 1.0);
}
