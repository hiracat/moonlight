struct VertexOutput
{
    float2 uv;
    float4 clip_position : SV_Position;
};

[shader("vertex")]
VertexOutput vertMain(uint vertex_index: SV_VertexID)
{
    const float2 positions[3] =
        float2[](float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0));

    float2       position = positions[vertex_index];
    VertexOutput o;
    o.uv = position * 0.5 + 0.5;
    o.clip_position = float4(position, 0.0, 1.0);
    return o;
}

// can use the same set number since this is a different pipeline that uses a
// different pipeline layout had to replace subpassinput with sampler2d for
// dynamic rendering
[[vk::binding(0, 0)]]
Sampler2D u_color;
// [[vk::binding(1, 0)]]
// Sampler2D u_normals;
// [[vk::binding(2, 0)]]
// Sampler2D u_position;

[shader("fragment")]
float4 fragMain(VertexOutput input) : SV_Target
{

    float3 combinedColor = u_color.Sample(input.uv).rgb;
    // float3 cc1 = u_normals.Sample(input.uv).rgb;
    // float3 cc2 = u_position.Sample(input.uv).rgb;
    return float4(combinedColor, 1);
    // return float4(combinedColor + 0.001 * (cc1 + cc2), 1);
}
