struct VertexInput
{
    float2 pos;
    float2 uv;
    float4 color;
};

struct VertexOutput
{
    float2 uv;
    float4 color;
    float4 clip_position : SV_Position;
};

struct PushConstants
{
    float2 screen_size;
};

[[vk::push_constant]]
ConstantBuffer<PushConstants> push_constants;

[shader("vertex")]
VertexOutput vertMain(VertexInput input)
{
    float2 ndc_pos;
    ndc_pos.x = (input.pos.x / push_constants.screen_size.x) * 2.0 - 1.0;
    ndc_pos.y = (input.pos.y / push_constants.screen_size.y) * 2.0 - 1.0;

    VertexOutput o;
    o.clip_position = float4(ndc_pos, 0.0, 1.0);
    o.uv = input.uv;
    o.color = input.color;
    return o;
}

[[vk::binding(0, 0)]]
Sampler2D tex;

[shader("fragment")]
float4 fragMain(VertexOutput input) : SV_Target
{
    float4 tex_color = tex.Sample(input.uv);
    return tex_color * input.color;
}
