#include "vehicle_asset.h"
#ifdef WITH_VEHICLE_GLB
#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>
#endif

namespace lidar_core::nodes::view {
std::shared_ptr<const VehicleAsset> VehicleAsset::load(const std::string& path) {
    if (path.empty()) return {};
#ifdef WITH_VEHICLE_GLB
    Assimp::Importer importer;
    importer.SetPropertyFloat(AI_CONFIG_PP_GSN_MAX_SMOOTHING_ANGLE,65.f);
    const auto* scene=importer.ReadFile(path,aiProcess_Triangulate|aiProcess_GenSmoothNormals|
                                       aiProcess_ValidateDataStructure);
    if (!scene || !scene->HasMeshes())
        throw std::invalid_argument("Cannot load vehicle "+path+": "+importer.GetErrorString());
    auto asset=std::make_shared<VehicleAsset>();
    auto xyz=[](aiVector3D p) { return cv::Vec3f(-p.z,-p.x,p.y); };
    auto visit=[&](auto& self,const aiNode* node,aiMatrix4x4 parent)->void {
        const auto transform=parent*node->mTransformation;
        auto normals=aiMatrix3x3(transform);
        normals.Inverse().Transpose();
        std::string name=node->mName.C_Str();
        for (unsigned i=0;i<node->mNumMeshes;++i) {
            const auto& m=*scene->mMeshes[node->mMeshes[i]];
            if (!m.HasNormals()) continue;
            auto& p=asset->parts.emplace_back();
            if (!name.compare(0,7,"frontL_") || !name.compare(0,7,"frontR_") ||
                !name.compare(0,6,"rearL_") || !name.compare(0,6,"rearR_")) {
                const bool front=name[0]=='f';
                p.hub={front?1.42f:-1.42f,name.at(front?5:4)=='L'?.89f:-.89f,.353f};
            }
            const auto& mat=*scene->mMaterials[m.mMaterialIndex];
            aiColor3D base(.6f,.6f,.6f),emit(0,0,0);
            mat.Get(AI_MATKEY_COLOR_DIFFUSE,base);
            mat.Get(AI_MATKEY_COLOR_EMISSIVE,emit);
            p.base={base.b,base.g,base.r};
            p.emit={emit.b,emit.g,emit.r};
            p.roughness=.36f;
            mat.Get(AI_MATKEY_METALLIC_FACTOR,p.metallic);
            mat.Get(AI_MATKEY_ROUGHNESS_FACTOR,p.roughness);
            for (unsigned j=0;j<m.mNumVertices;++j) {
                p.vertices.push_back(xyz(transform*m.mVertices[j]));
                p.normals.push_back(cv::normalize(xyz(normals*m.mNormals[j])));
            }
            for (unsigned j=0;j<m.mNumFaces;++j) if (m.mFaces[j].mNumIndices==3) {
                const auto* a=m.mFaces[j].mIndices;
                p.triangles.emplace_back(a[0],a[1],a[2]);
            }
        }
        for (unsigned i=0;i<node->mNumChildren;++i) self(self,node->mChildren[i],transform);
    };
    visit(visit,scene->mRootNode,aiMatrix4x4{});
    if (asset->parts.empty()) throw std::invalid_argument("No vehicle triangles");
    return asset;
#else
    throw std::invalid_argument("Install libassimp-dev and rerun CMake for GLB vehicles");
#endif
}
} // namespace lidar_core::nodes::view
