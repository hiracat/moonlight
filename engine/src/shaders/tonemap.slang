[[vk::binding(0,0)]]
Sampler2D hdr_color;

[shader("fragment")]
float4 fragMain(float2 in_uv) : SV_Target {
    float3 hdr = hdr_color.Sample(in_uv).rgb;
    // Reinhard tonemap
    float3 ldr = hdr / (hdr + float3(1.0));
    return float4(ldr, 1.0);
}

struct VertOut {
    float2 out_uv;
    float4 position : SV_Position;
};

[shader("vertex")]
VertOut vertMain(uint index : SV_VertexID) {
    const float2 positions[3] = {
        float2(-1.0, -1.0), 
        float2(-1.0, 3.0), 
        float2(3.0, -1.0)
    };
    float2 position     = positions[index];
    VertOut o;
    o.out_uv = position * 0.5 + 0.5;
    o.position = float4(position, 0.0, 1.0);
    return o;
}
