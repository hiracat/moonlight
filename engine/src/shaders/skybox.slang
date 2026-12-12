struct VOut
{
    float4 position : SV_Position;
    float2 uv;
}


[shader("vertex")]
VOut vertMain(uint index : SV_VertexID) {
    static const float2 positions[3] = {
        float2(-1.0, -1.0),
        float2(-1.0, 3.0),
        float2(3.0, -1.0)
    };


    VOut o;
    o.position = float4(positions[index], 0.0, 1.0);
    o.uv          = positions[index] * 0.5 + 0.5;
    return o;
}


struct Camera {
    float4x4 view;
    float4x4 proj;
    float4x4 inverse_view;
    float4x4 inverse_proj;
};
[[vk::binding(0, 0)]]  // (binding, set)
ConstantBuffer<Camera> camera;

[[vk::binding(0, 1)]]
SamplerCube skybox;

[shader("fragment")]
float4 fragMain(float2 uv) : SV_Target{
    // Convert from screen space (0,0 to 1,1) to NDC (-1,-1 to 1,1)
    float4 clip_space = float4(uv * 2.0 - 1.0, 1.0, 1.0);
    // Unproject from clip space to view space (still in homogeneous coords which are coordinates with a w component that is not 1,
    // projected into the camera cube, with w encoding the amount of projection)
    float4 view_homogeneous = mul(camera.inverse_proj, clip_space);
    // Perspective division: convert from homogeneous to Cartesian coordinates relative to the camera(in camera space)
    float4 view_space = view_homogeneous / view_homogeneous.w;
    // gives us direction in world space by undooing the view matrix( go from camera space to world space)
    // only using the mat3 discards translation info, leaving behind only rotation
    float3 world_dir = normalize(mul(float3x3(camera.inverse_view) , normalize(view_space.xyz)));

    float4 finalColor = float4(skybox.Sample(world_dir).rgb, 1.0);
    return finalColor;
}
