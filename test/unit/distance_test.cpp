#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

#include <Eigen/Core>

#include <celmath/distance.h>

#include <doctest.h>

namespace math = celestia::math;

namespace
{

// Brute-force distance to the ellipsoid surface: search a longitude/latitude
// grid, then repeatedly refine the grid around the best sample.
double
bruteForceDistance(const Eigen::Vector3d& p, const Eigen::Vector3d& semiAxes)
{
    constexpr double pi = std::numbers::pi;
    double best = std::numeric_limits<double>::infinity();
    double bestLon = 0.0;
    double bestLat = 0.0;
    double lon0 = -pi;
    double lat0 = -pi / 2.0;
    double lonStep = pi / 180.0;
    double latStep = pi / 180.0;
    int lonSteps = 360;
    int latSteps = 180;
    for (int level = 0; level < 6; ++level)
    {
        for (int i = 0; i <= lonSteps; ++i)
        {
            double lon = lon0 + i * lonStep;
            for (int j = 0; j <= latSteps; ++j)
            {
                double lat = std::clamp(lat0 + j * latStep, -pi / 2.0, pi / 2.0);
                Eigen::Vector3d s(std::cos(lat) * std::cos(lon), std::cos(lat) * std::sin(lon), std::sin(lat));
                double d = (s.cwiseProduct(semiAxes) - p).norm();
                if (d < best)
                {
                    best = d;
                    bestLon = lon;
                    bestLat = lat;
                }
            }
        }
        lon0 = bestLon - 2.0 * lonStep;
        lat0 = bestLat - 2.0 * latStep;
        lonStep /= 50.0;
        latStep /= 50.0;
        lonSteps = 200;
        latSteps = 200;
    }
    return best;
}

} // end unnamed namespace

TEST_SUITE_BEGIN("Distance");

TEST_CASE("distanceToEllipsoid matches a sphere")
{
    Eigen::Vector3d axes(6371.0, 6371.0, 6371.0);
    CHECK(math::distanceToEllipsoid(Eigen::Vector3d(7000.0, 0.0, 0.0), axes) == doctest::Approx(629.0));
    CHECK(math::distanceToEllipsoid(Eigen::Vector3d(3000.0, -4000.0, 5000.0), axes) ==
          doctest::Approx(std::sqrt(50.0e6) - 6371.0));
    CHECK(math::distanceToEllipsoid(Eigen::Vector3d(1000.0, 2000.0, -500.0), axes) ==
          doctest::Approx(std::sqrt(5.25e6) - 6371.0));
    CHECK(math::distanceToEllipsoid(Eigen::Vector3d(0.0, 0.0, 0.0), axes) == doctest::Approx(-6371.0));
}

TEST_CASE("distanceToEllipsoid on the axes of an oblate spheroid")
{
    // Saturn; the polar axis is y in Celestia's body-fixed frame
    Eigen::Vector3d axes(60268.0, 54364.0, 60268.0);

    // 1000 km above the pole is 4904 km closer to the centre than the
    // equatorial radius
    CHECK(math::distanceToEllipsoid(Eigen::Vector3d(0.0, 55364.0, 0.0), axes) == doctest::Approx(1000.0));
    CHECK(math::distanceToEllipsoid(Eigen::Vector3d(0.0, -55364.0, 0.0), axes) == doctest::Approx(1000.0));
    CHECK(math::distanceToEllipsoid(Eigen::Vector3d(61268.0, 0.0, 0.0), axes) == doctest::Approx(1000.0));
    CHECK(math::distanceToEllipsoid(Eigen::Vector3d(0.0, 0.0, -61268.0), axes) == doctest::Approx(1000.0));

    // Inside, the poles are the nearest surface points to the centre
    CHECK(math::distanceToEllipsoid(Eigen::Vector3d(0.0, 0.0, 0.0), axes) == doctest::Approx(-54364.0));
    CHECK(math::distanceToEllipsoid(Eigen::Vector3d(0.0, 54000.0, 0.0), axes) == doctest::Approx(-364.0));
}

TEST_CASE("distanceToEllipsoid inside a triaxial ellipsoid")
{
    Eigen::Vector3d axes(3.0, 2.0, 1.0);
    // On the long axis, closer than (a^2 - c^2) / a to the centre, the
    // nearest surface point is off the axis.
    double x = 1.0;
    double expected = std::sqrt(1.0 - x * x / (9.0 - 1.0));
    CHECK(math::distanceToEllipsoid(Eigen::Vector3d(x, 0.0, 0.0), axes) == doctest::Approx(-expected));
    // Further out the end of the axis is nearest
    CHECK(math::distanceToEllipsoid(Eigen::Vector3d(2.9, 0.0, 0.0), axes) == doctest::Approx(-0.1));
}

TEST_CASE("distanceToEllipsoid matches a brute-force search")
{
    const Eigen::Vector3d axesList[] = {
        { 60268.0, 54364.0, 60268.0 },
        { 3.0, 2.0, 1.0 },
        { 1.0, 3.0, 2.0 },
        { 0.5, 0.5, 2.0 },
    };
    // Points in units of the semi-axes
    const Eigen::Vector3d points[] = {
        { 1.2, 0.4, -0.7 },
        { 0.3, 0.2, 0.1 },
        { -0.8, -0.5, 0.0 },
        { 0.0, 0.6, 0.9 },
        { 2.0, -3.0, 4.0 },
        { 0.0, 0.0, 0.5 },
        { 1.01, 0.0, 0.0 },
    };

    for (const auto& axes : axesList)
    {
        for (const auto& u : points)
        {
            Eigen::Vector3d p = u.cwiseProduct(axes);
            double brute = bruteForceDistance(p, axes);
            double expected = u.squaredNorm() < 1.0 ? -brute : brute;
            CAPTURE(axes.transpose());
            CAPTURE(p.transpose());
            CHECK(math::distanceToEllipsoid(p, axes) ==
                  doctest::Approx(expected).epsilon(1.0e-6).scale(axes.maxCoeff()));
        }
    }
}

TEST_SUITE_END();
