[[vk::binding(0, 0)]]
[[vk::image_format("rgb10_a2")]]
RWTexture2D image;

[shader("compute")]
[numthreads(8, 8, 1)]
void compMain(uint3 tid: SV_DispatchThreadID)
{
    uint width, height;
    image.GetDimensions(width, height);

    if (tid.x >= width || tid.y >= height)
        return;

    float4 color = image[tid.xy];
    image[tid.xy] = float4(1.0 - color.rgb, color.a);
}
