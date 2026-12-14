struct TerrainData
{
    float size;       // world size of terrain
    float height;     // max height scale
    int   resolution; // how many vertices per side e.g. 256
};
[[vk::binding(0, 0)]]
ConstantBuffer<TerrainData> terrain;

struct ViewProjUBO
{
    float4x4 view;
    float4x4 projection;
};
[[vk::binding(0, 1)]]
ConstantBuffer<ViewProjUBO> vp_uniforms;

[[vk::binding(0, 2)]]
Sampler2D heightmap;

struct HeightMapOut
{
    float4 clip_pos : SV_Position;
    float3 color;
    float3 normal;
    float4 world_position;
    float2 uv;
};

[shader("vertex")]
HeightMapOut vertMain(uint index: SV_VertexID)
{
    // the index of which quad in all the quads
    int quad_index = index / 6;
    // the vertex within that quad
    int vert_index = index % 6;

    // which quad in the grid (row, col)
    int col = quad_index % (terrain.resolution - 1);
    int row = quad_index / (terrain.resolution - 1);

    // then this goes through all the combinations to make a proper quad
    int offsets_y[6] = int[](0, 1, 0, 0, 1, 1);
    // vertex index 0 has no offset, 1 does, 2 doesnt, 3 ...
    int offsets_x[6] = int[](0, 0, 1, 1, 0, 1);

    // the x coordinate, + the row/col
    int x = col + offsets_x[vert_index];
    int y = row + offsets_y[vert_index];

    // one massive texture for the whole terrain, might need to make this tile later, just add an extra modulo
    float2       uv = float2(x, y) / float(terrain.resolution - 1);
    HeightMapOut o;
    o.uv = uv;

    // sample height from red channel
    float height = heightmap.SampleLevel(uv, 0).r * terrain.height;

    // convert to world position
    // center terrain, * by world size
    float2 xz = (uv - 0.5) * terrain.size;
    // convert to world coordinates
    float4 world_pos = float4(xz.x, height, xz.y, 1.0);

    uint w, h;
    heightmap.GetDimensions(w, h);
    float2 texel = 1.0 / float2(w, h);
    float  hL = heightmap.SampleLevel(uv - float2(texel.x, 0), 0).r * terrain.height;
    float  hR = heightmap.SampleLevel(uv + float2(texel.x, 0), 0).r * terrain.height;
    float  hD = heightmap.SampleLevel(uv - float2(0, texel.y), 0).r * terrain.height;
    float  hU = heightmap.SampleLevel(uv + float2(0, texel.y), 0).r * terrain.height;

    float world_texel = terrain.size / float(terrain.resolution - 1);
    o.normal = normalize(float3(hL - hR, 2.0 * world_texel, hD - hU));
    o.uv = uv;
    o.world_position = world_pos;

    float t = heightmap.SampleLevel(uv, 0).r; // 0..1 normalized height
    float slope = o.normal.y;                 // 1=flat, 0=vertical cliff

    // Biome colours
    float3 deep_water = float3(0.04, 0.12, 0.28);
    float3 shallow_water = float3(0.10, 0.28, 0.48);
    float3 sand = float3(0.72, 0.65, 0.44);
    float3 grass_lo = float3(0.22, 0.48, 0.14);
    float3 grass_hi = float3(0.16, 0.36, 0.10);
    float3 rock = float3(0.40, 0.36, 0.30);
    float3 rock_dark = float3(0.28, 0.25, 0.20);
    float3 snow = float3(0.88, 0.90, 0.94);

    float3 color;
    if (t < 0.28)
    {
        color = lerp(deep_water, shallow_water, smoothstep(0.0, 0.22, t));
        color = lerp(color, sand, smoothstep(0.22, 0.28, t));
    }
    else if (t < 0.50)
    {
        color = lerp(sand, grass_lo, smoothstep(0.28, 0.36, t));
        color = lerp(color, grass_hi, smoothstep(0.40, 0.50, t));
    }
    else if (t < 0.72)
    {
        color = lerp(grass_hi, rock, smoothstep(0.50, 0.62, t));
        color = lerp(color, rock_dark, smoothstep(0.62, 0.72, t));
    }
    else
    {
        color = lerp(rock_dark, snow, smoothstep(0.72, 0.88, t));
    }

    // Steep slopes override with bare rock regardless of elevation
    color = lerp(rock_dark, color, smoothstep(0.45, 0.80, slope));

    o.color = color;

    // camera project
    o.clip_pos = mul(vp_uniforms.projection, mul(vp_uniforms.view, world_pos));
    return o;
}

struct FragOut
{
    float4 color : SV_Target0;
    float3 normal : SV_Target1;
    float4 position : SV_Target2;
}

[shader("fragment")]
FragOut fragMain(HeightMapOut params)
{

    FragOut o;
    o.color = float4(params.color, 1);
    o.normal = params.normal;
    o.position = params.world_position;
    return o;
}
