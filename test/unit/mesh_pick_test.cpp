#include <cstring>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include <celmodel/mesh.h>

#include <doctest.h>

using namespace cmod;

namespace
{

Mesh
makeMesh(const std::vector<Eigen::Vector3f>& positions,
         PrimitiveGroupType prim,
         std::vector<Index32>&& indices)
{
    std::vector<VWord> vertexData(positions.size() * 3);
    std::memcpy(vertexData.data(), positions.data(), vertexData.size() * sizeof(VWord));

    Mesh mesh;
    REQUIRE(mesh.setVertexDescription(VertexDescription({
        VertexAttribute(VertexAttributeSemantic::Position, VertexAttributeFormat::Float3, 0),
    })));
    mesh.setVertices(static_cast<unsigned int>(positions.size()), std::move(vertexData));
    mesh.addGroup(prim, 0, std::move(indices));
    return mesh;
}

// Cast a ray along -z through the point (x, y) and return the picked
// primitive index.
unsigned int
pickAt(const Mesh& mesh, double x, double y)
{
    Mesh::PickResult result;
    REQUIRE(mesh.pick(Eigen::Vector3d(x, y, 10.0), Eigen::Vector3d(0.0, 0.0, -1.0), &result));
    REQUIRE(result.group == mesh.getGroup(0));
    CHECK(result.distance == doctest::Approx(10.0));
    return result.primitiveIndex;
}

} // end unnamed namespace

TEST_SUITE_BEGIN("Mesh");

TEST_CASE("Mesh pick reports triangle strip primitive indices")
{
    // A strip along the x axis: vertex k is at (k / 2, k % 2), so triangle j
    // uses vertices j, j + 1 and j + 2.
    std::vector<Eigen::Vector3f> positions;
    std::vector<Index32> indices;
    for (int k = 0; k < 8; ++k)
    {
        positions.emplace_back(static_cast<float>(k / 2), static_cast<float>(k % 2), 0.0f);
        indices.push_back(static_cast<Index32>(k));
    }

    Mesh mesh = makeMesh(positions, PrimitiveGroupType::TriStrip, std::move(indices));
    REQUIRE(mesh.getGroup(0)->getPrimitiveCount() == 6);

    for (unsigned int j = 0; j < 6; ++j)
    {
        Eigen::Vector3d centroid = (positions[j] + positions[j + 1] + positions[j + 2]).cast<double>() / 3.0;
        CAPTURE(j);
        CHECK(pickAt(mesh, centroid.x(), centroid.y()) == j);
    }
}

TEST_CASE("Mesh pick reports triangle fan primitive indices")
{
    // A fan around the origin: triangle j uses vertices 0, j + 1 and j + 2.
    std::vector<Eigen::Vector3f> positions{
        { 0.0f, 0.0f, 0.0f },
        { 1.0f, 0.0f, 0.0f },
        { 1.0f, 1.0f, 0.0f },
        { 0.0f, 1.0f, 0.0f },
        { -1.0f, 1.0f, 0.0f },
        { -1.0f, 0.0f, 0.0f },
    };

    Mesh mesh = makeMesh(positions, PrimitiveGroupType::TriFan, { 0, 1, 2, 3, 4, 5 });
    REQUIRE(mesh.getGroup(0)->getPrimitiveCount() == 4);

    for (unsigned int j = 0; j < 4; ++j)
    {
        Eigen::Vector3d centroid = (positions[0] + positions[j + 1] + positions[j + 2]).cast<double>() / 3.0;
        CAPTURE(j);
        CHECK(pickAt(mesh, centroid.x(), centroid.y()) == j);
    }
}

TEST_CASE("Mesh pick reports triangle list primitive indices")
{
    std::vector<Eigen::Vector3f> positions{
        { 0.0f, 0.0f, 0.0f },
        { 1.0f, 0.0f, 0.0f },
        { 0.0f, 1.0f, 0.0f },
        { 2.0f, 0.0f, 0.0f },
        { 3.0f, 0.0f, 0.0f },
        { 2.0f, 1.0f, 0.0f },
    };

    Mesh mesh = makeMesh(positions, PrimitiveGroupType::TriList, { 0, 1, 2, 3, 4, 5 });
    REQUIRE(mesh.getGroup(0)->getPrimitiveCount() == 2);

    CHECK(pickAt(mesh, 0.25, 0.25) == 0);
    CHECK(pickAt(mesh, 2.25, 0.25) == 1);
}

TEST_SUITE_END();
