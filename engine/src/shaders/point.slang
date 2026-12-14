struct VertexOutput
{
    float2 uv;
    float4 clip_position : SV_Position;
};

[shader("vertex")]
VertexOutput vertMain(uint vertex_index: SV_VertexID)
{
    const float2 positions[3] = float2[](float2(-1.0, -1.0), float2(-1.0, 3.0), float2(3.0, -1.0));
    float2       position = positions[vertex_index];
    VertexOutput o;
    o.uv = position * 0.5 + 0.5;
    o.clip_position = float4(position, 0.0, 1.0);
    return o;
}

// can use the same set number since this is a different pipeline that uses a different pipeline layout
// had to replace subpassinput with sampler2d for dynamic rendering
[[vk::binding(0, 0)]]
Sampler2D u_color;
[[vk::binding(1, 0)]]
Sampler2D u_normals;
[[vk::binding(2, 0)]]
Sampler2D u_position;
// this needs a different set since it is rebound per object, since it is in a different grahpics pipeline it still uses set index one because different pipeline layout
struct PointLight
{
    float3 position;
    float  _padding;
    float3 color;
    float  brightness;
    float  linear;    // Controls linear distance falloff
    float  quadratic; // Controls quadratic distance falloff
}
[[vk::binding(0, 1)]]
ConstantBuffer<PointLight> point;

// Simple Reinhard tonemapping function
float3 toneMap(float3 color, float exposure)
{
    // Apply exposure adjustment
    color *= exposure;

    // Apply Reinhard tonemapping formula
    color = color / (float3(1.0) + color);

    // Optional gamma correction
    color = pow(color, float3(1.0 / 2.2));

    return color;
}

[shader("fragment")]
float4 fragMain(VertexOutput input) : SV_Target
{
    float3 fragPos = u_position.Sample(input.uv).xyz;
    float3 lightDirection = normalize(point.position - fragPos);
    float  distance = length(point.position - fragPos);
    float  attenuation = 1.0 / (1 + point.linear * distance + point.quadratic * distance * distance);

    float  diffuseIntensity = max(dot(normalize(u_normals.Sample(input.uv).rgb), lightDirection), 0.0);
    float3 diffuseColor = diffuseIntensity * point.color;

    diffuseColor *= attenuation * point.brightness;

    float3 combinedColor = diffuseColor * u_color.Sample(input.uv).rgb;
    return float4(combinedColor, 1);
    // f_color = float4(toneMap(combinedColor, 1.0), 1.0);
}
