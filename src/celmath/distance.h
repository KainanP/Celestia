// distance.h
//
// Copyright (C) 2002, Chris Laurel <claurel@shatters.net>
//
// Distance calculation for various geometric objects.
//
// This program is free software; you can redistribute it and/or
// modify it under the terms of the GNU General Public License
// as published by the Free Software Foundation; either version 2
// of the License, or (at your option) any later version.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace celestia::math
{
template<class T> T distance(const Eigen::Matrix<T, 3, 1>& p, const Eigen::ParametrizedLine<T, 3>& r)
{
    T t = ((p - r.origin()).dot(r.direction())) / r.direction().squaredNorm();
    if (t <= static_cast<T>(0))
        return (p - r.origin()).norm();
    else
        return (p - r.pointAt(t)).norm();
}

namespace detail
{
// Point to ellipse and point to ellipsoid distance, following David Eberly,
// "Distance from a Point to an Ellipse, an Ellipsoid, or a Hyperellipsoid",
// Geometric Tools. The semi-axes must be sorted in decreasing order and the
// point must lie in the first quadrant/octant.

// Enough bisection steps to reach any representable root
template<class T>
constexpr int maxBisections = std::numeric_limits<T>::digits - std::numeric_limits<T>::min_exponent;

template<class T> T
ellipseRoot(T r0, T z0, T z1, T g)
{
    T n0 = r0 * z0;
    T s0 = z1 - T(1);
    T s1 = g < T(0) ? T(0) : std::hypot(n0, z1) - T(1);
    T s = T(0);
    for (int i = 0; i < maxBisections<T>; ++i)
    {
        s = (s0 + s1) / T(2);
        if (s == s0 || s == s1)
            break;
        T ratio0 = n0 / (s + r0);
        T ratio1 = z1 / (s + T(1));
        g = ratio0 * ratio0 + ratio1 * ratio1 - T(1);
        if (g > T(0))
            s0 = s;
        else if (g < T(0))
            s1 = s;
        else
            break;
    }
    return s;
}

template<class T> T
ellipsoidRoot(T r0, T r1, T z0, T z1, T z2, T g)
{
    T n0 = r0 * z0;
    T n1 = r1 * z1;
    T s0 = z2 - T(1);
    T s1 = g < T(0) ? T(0) : std::hypot(n0, n1, z2) - T(1);
    T s = T(0);
    for (int i = 0; i < maxBisections<T>; ++i)
    {
        s = (s0 + s1) / T(2);
        if (s == s0 || s == s1)
            break;
        T ratio0 = n0 / (s + r0);
        T ratio1 = n1 / (s + r1);
        T ratio2 = z2 / (s + T(1));
        g = ratio0 * ratio0 + ratio1 * ratio1 + ratio2 * ratio2 - T(1);
        if (g > T(0))
            s0 = s;
        else if (g < T(0))
            s1 = s;
        else
            break;
    }
    return s;
}

// e0 >= e1 > 0, y0 >= 0, y1 >= 0
template<class T> T
distancePointEllipse(T e0, T e1, T y0, T y1)
{
    if (y1 > T(0))
    {
        if (y0 > T(0))
        {
            T z0 = y0 / e0;
            T z1 = y1 / e1;
            T g = z0 * z0 + z1 * z1 - T(1);
            if (g == T(0))
                return T(0);

            T r0 = (e0 / e1) * (e0 / e1);
            T sbar = ellipseRoot(r0, z0, z1, g);
            T x0 = r0 * y0 / (sbar + r0);
            T x1 = y1 / (sbar + T(1));
            return std::hypot(x0 - y0, x1 - y1);
        }

        return std::abs(y1 - e1);
    }

    T numer0 = e0 * y0;
    T denom0 = e0 * e0 - e1 * e1;
    if (numer0 < denom0)
    {
        T xde0 = numer0 / denom0;
        T x0 = e0 * xde0;
        T x1 = e1 * std::sqrt(T(1) - xde0 * xde0);
        return std::hypot(x0 - y0, x1);
    }

    return std::abs(y0 - e0);
}

// e0 >= e1 >= e2 > 0, y0 >= 0, y1 >= 0, y2 >= 0
template<class T> T
distancePointEllipsoid(T e0, T e1, T e2, T y0, T y1, T y2)
{
    if (y2 > T(0))
    {
        if (y1 > T(0))
        {
            if (y0 > T(0))
            {
                T z0 = y0 / e0;
                T z1 = y1 / e1;
                T z2 = y2 / e2;
                T g = z0 * z0 + z1 * z1 + z2 * z2 - T(1);
                if (g == T(0))
                    return T(0);

                T r0 = (e0 / e2) * (e0 / e2);
                T r1 = (e1 / e2) * (e1 / e2);
                T sbar = ellipsoidRoot(r0, r1, z0, z1, z2, g);
                T x0 = r0 * y0 / (sbar + r0);
                T x1 = r1 * y1 / (sbar + r1);
                T x2 = y2 / (sbar + T(1));
                return std::hypot(x0 - y0, x1 - y1, x2 - y2);
            }

            return distancePointEllipse(e1, e2, y1, y2);
        }

        if (y0 > T(0))
            return distancePointEllipse(e0, e2, y0, y2);

        return std::abs(y2 - e2);
    }

    T denom0 = e0 * e0 - e2 * e2;
    T denom1 = e1 * e1 - e2 * e2;
    T numer0 = e0 * y0;
    T numer1 = e1 * y1;
    if (numer0 < denom0 && numer1 < denom1)
    {
        T xde0 = numer0 / denom0;
        T xde1 = numer1 / denom1;
        T discr = T(1) - xde0 * xde0 - xde1 * xde1;
        if (discr > T(0))
        {
            T x0 = e0 * xde0;
            T x1 = e1 * xde1;
            T x2 = e2 * std::sqrt(discr);
            return std::hypot(x0 - y0, x1 - y1, x2);
        }
    }

    return distancePointEllipse(e0, e1, y0, y1);
}
} // end namespace detail

/*! Return the distance from the point p to the surface of the ellipsoid
 *  centred at the origin with the given axis-aligned semi-axes. The result
 *  is negative when p is inside the ellipsoid. All semi-axes must be
 *  positive.
 */
template<class T> T
distanceToEllipsoid(const Eigen::Matrix<T, 3, 1>& p, const Eigen::Matrix<T, 3, 1>& semiAxes)
{
    std::array<int, 3> order{ 0, 1, 2 };
    std::sort(order.begin(), order.end(), [&semiAxes](int a, int b) { return semiAxes[a] > semiAxes[b]; });

    T d = detail::distancePointEllipsoid(semiAxes[order[0]], semiAxes[order[1]], semiAxes[order[2]],
                                         std::abs(p[order[0]]), std::abs(p[order[1]]), std::abs(p[order[2]]));
    return p.cwiseQuotient(semiAxes).squaredNorm() < T(1) ? -d : d;
}
}
