struct Vertex
{
    float3 position;
    float3 normal;
    float2 uv;
}

struct FragInput
{
    float4 clip_position : SV_Position;
    float3 color;
    float3 normal;
    float4 world_position;
    float2 uv;
}

struct FragOutput
{
    float4 color : SV_Target0;
    float3 normal : SV_Target1;
    float4 world_position : SV_Target2;
}

struct ModelUBO
{
    float4x4 model;
    float4x4 normals;
};

[[vk::binding(0, 0)]]
ConstantBuffer<ModelUBO> model;
// per frame so updated at start of command buffer
struct ViewProjUBO
{
    float4x4 view;
    float4x4 projection;
};
[[vk::binding(0, 1)]]
ConstantBuffer<ViewProjUBO> vp_uniforms;

[shader("vertex")]
FragInput staticVertMain(Vertex vertex)
{
    FragInput o;
    o.clip_position = mul(vp_uniforms.projection, mul(vp_uniforms.view, mul(model.model, float4(vertex.position, 1.0))));

    o.color = float3(1.0, 1.0, 1.0);
    o.normal = normalize(mul(float3x3(model.normals), vertex.normal));

    o.world_position = mul(model.model, float4(vertex.position, 1.0));
    o.uv = vertex.uv;
    return o;
}

struct AnimatedVertex
{
    float3 position;
    float3 normal;
    float2 uv;
    uint4  in_boneIDs;
    float4 in_weights;
}
[[vk::binding(0, 3)]]
StructuredBuffer<float4x4, Std430DataLayout> bone_transforms;

[[vk::binding(1, 3)]]
StructuredBuffer<float3x3, Std430DataLayout> bone_normal_transforms;

float3 applyBoneTransform(float4 p, uint4 bones_ids, float4 weights)
{
    float3 result = float3(0.0);
    for (int i = 0; i < 4; ++i)
    {
        float4x4 boneTransform = bone_transforms[bones_ids[i]];
        result += weights[i] * mul(boneTransform, p).xyz;
    }
    return result;
}
// Normals represent the orientation of a surface (a plane), not a vector attached to a point.
// They must be transformed so that they remain perpendicular to the surface after transformation.
// For non-uniform scaling, transforming normals with the same matrix as positions breaks this perpendicularity,
// so normals must be transformed using the inverse-transpose of the linear part of the transform.
float3 skinNormal(float3 n, uint4 bone_ids, float4 weights)
{
    float3 result = float3(0.0);
    for (int i = 0; i < 4; ++i)
    {
        float3x3 normalTransform = bone_normal_transforms[bone_ids[i]];
        result += weights[i] * mul(normalTransform, n);
    }
    return normalize(result);
}

[shader("vertex")]
FragInput animatedVertMain(AnimatedVertex vertex)
{
    float3    position = applyBoneTransform(float4(vertex.position, 1.0), vertex.in_boneIDs, vertex.in_weights);
    float3    normal = skinNormal(vertex.normal, vertex.in_boneIDs, vertex.in_weights);
    FragInput o;

    o.clip_position =
        mul(vp_uniforms.projection,
            mul(vp_uniforms.view,
                mul(model.model,
                    float4(position, 1.0))));

    o.uv = vertex.uv;
    o.normal = normalize(mul(model.normals, float4(normal, 0.0)).xyz);
    o.world_position = mul(model.model, float4(position, 1.0));
    o.color = float3(1.0);
    return o;
}

struct MaterialUBO
{
    float clip_cutoff;
};
[[vk::binding(1, 2)]]
ConstantBuffer<MaterialUBO> material;
[[vk::binding(0, 2)]]
Sampler2D tex1;

[shader("fragment")]
FragOutput clippedFragMain(FragInput input)
{
    float4 sampled = tex1.Sample(input.uv);

    if (sampled.a < material.clip_cutoff)
    {
        discard;
    }

    FragOutput o;
    // change to sampler texture again
    o.color = tex1.Sample(input.uv);
    o.normal = normalize(input.normal);
    o.world_position = input.world_position;
    return o;
}

[shader("fragment")]
FragOutput fragMain(FragInput input)
{
    float3 color = tex1.Sample(input.uv).xyz;

    FragOutput o;
    o.color = float4(color, 1);
    o.normal = input.normal;
    o.world_position = input.world_position;
    return o;
}
