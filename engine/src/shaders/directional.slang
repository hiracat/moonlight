struct VertexOutput
{
    float2 uv;
    float4 clip_position : SV_Position;
};
[shader("vertex")]
VertexOutput vertMain(uint vertex: SV_VertexID)
{
    const float2 positions[3] = float2[](float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0));
    float2       position = positions[vertex];
    VertexOutput o;
    o.uv = position * 0.5 + 0.5;
    o.clip_position = float4(position, 0.0, 1.0);
    return o;
}

// can use the same set number since this is a different pipeline that uses a different pipeline layout
// had to replace subpassinput with sampler2d for dynamic rendering
[[vk_binding(0, 0)]]
Sampler2D u_color;
[[vk_binding(1, 0)]]
Sampler2D u_normals;
[[vk_binding(2, 0)]]
Sampler2D u_position;

struct DirectionalLight
{
    float4 position;
    float3 color;
};

[[vk_binding(0, 1)]]
ConstantBuffer<DirectionalLight> directional;

[shader("fragment")]
float4 fragMain(VertexOutput input) : SV_Target
{
    float3 light_direction = normalize(directional.position.xyz - u_normals.Sample(input.uv).xyz);

    float  directional_intensity = max(dot(normalize(u_normals.Sample(input.uv).rgb), light_direction), 0.0);
    float3 directional_color = directional_intensity * directional.color;
    float3 combined_color = directional_color * u_color.Sample(input.uv).rgb;
    return float4(combined_color, 1.0);
    // f_color = vec3(gl_FragDepth, 0,0);
    // f_color = vec4(1.0, 0.2, 2.6, 1.0);
}
