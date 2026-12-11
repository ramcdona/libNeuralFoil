//
// This file is released under the terms of the MIT License as detailed in the
// LICENSE.txt file which accompanies this software.
//

#define _USE_MATH_DEFINES
#include <cmath>

#include "../include/neuralfoil.h"

#include "test_helpers.h"
#include "test_threads.h"

#include <cstdio>
#include <thread>
#include <vector>

namespace
{

// Every output of every public evaluation at one angle of attack, in one vector.
std::vector < double > evaluate_all( const nf::neuralfoil & nf, const double alpharad )
{
    const std::vector < double > CST_up = {
        0.18109497123192536, 0.2126841855378795, 0.28098503347171055,
        0.24864887442714956, 0.2402814006497832, 0.2726284343621469,
        0.2577647399772107, 0.27817638080391327
    };

    const std::vector < double > CST_low = {
        -0.16965145937914555, -0.09364138259246524, -0.06345895875250755,
        -0.006796600807436377, -0.09024470493931744, 0.020818449122134496,
        -0.03575216051938629, -0.0022362344439678192
    };

    const double CST_le = 0.10647339061374347;
    const double CST_te = 0.0025720113171501307;
    const double Re = 1000302.1671445925;

    std::vector < double > out;
    double s[ 6 ];
    std::vector < double > u_ue, l_ue, u_th, l_th, u_h, l_h;
    std::vector < std::vector < double > > jacobian;

    nf.evaluate( s[ 0 ], s[ 1 ], s[ 2 ], s[ 3 ], s[ 4 ], s[ 5 ], CST_up, CST_low, CST_le, CST_te, alpharad, Re );
    out.insert( out.end(), s, s + 6 );

    nf.evaluate( s[ 0 ], s[ 1 ], s[ 2 ], s[ 3 ], s[ 4 ], s[ 5 ], u_ue, l_ue, u_th, l_th, u_h, l_h,
                 CST_up, CST_low, CST_le, CST_te, alpharad, Re );
    out.insert( out.end(), s, s + 6 );
    out.insert( out.end(), u_th.begin(), u_th.end() );

    nf.evaluate_with_derivatives( s[ 0 ], s[ 1 ], s[ 2 ], s[ 3 ], s[ 4 ], s[ 5 ], jacobian,
                                  CST_up, CST_low, CST_le, CST_te, alpharad, Re );
    for ( size_t i = 0; i < jacobian.size(); i++ )
    {
        out.insert( out.end(), jacobian[ i ].begin(), jacobian[ i ].end() );
    }

    nf.evaluate_with_derivatives( s[ 0 ], s[ 1 ], s[ 2 ], s[ 3 ], s[ 4 ], s[ 5 ], u_ue, l_ue, u_th, l_th, u_h, l_h,
                                  jacobian, CST_up, CST_low, CST_le, CST_te, alpharad, Re, 9.0, 1.0, 1.0 );
    for ( size_t i = 0; i < jacobian.size(); i++ )
    {
        out.insert( out.end(), jacobian[ i ].begin(), jacobian[ i ].end() );
    }

    nf.evaluate_with_derivatives_wrt( s[ 0 ], s[ 1 ], s[ 2 ], s[ 3 ], s[ 4 ], s[ 5 ], jacobian,
                                      { nf::neuralfoil::IN_ALPHA, nf::neuralfoil::IN_RE },
                                      CST_up, CST_low, CST_le, CST_te, alpharad, Re );
    for ( size_t i = 0; i < jacobian.size(); i++ )
    {
        out.insert( out.end(), jacobian[ i ].begin(), jacobian[ i ].end() );
    }

    nf.evaluate_with_derivatives_of( s[ 0 ], s[ 1 ], s[ 2 ], s[ 3 ], s[ 4 ], s[ 5 ], jacobian,
                                     { nf::neuralfoil::OUT_CD },
                                     CST_up, CST_low, CST_le, CST_te, alpharad, Re );
    for ( size_t i = 0; i < jacobian.size(); i++ )
    {
        out.insert( out.end(), jacobian[ i ].begin(), jacobian[ i ].end() );
    }

    return out;
}

} // namespace

bool test_threads()
{
    bool success = true;

    nf::neuralfoil nf;
    nf.load( "nn-xlarge.npz", "scaled_input_distribution.npz" );

    const int ncase = 16;
    const int nthread = 8;
    const int nrepeat = 4;

    std::vector < double > alpharad( ncase );
    std::vector < std::vector < double > > serial( ncase );
    for ( int k = 0; k < ncase; k++ )
    {
        alpharad[ k ] = ( -4.0 + k ) * M_PI / 180.0;
        serial[ k ] = evaluate_all( nf, alpharad[ k ] );
    }

    // Each thread evaluates every case on the one model, starting at a different case, and keeps the largest
    // difference from the serial results.
    std::vector < double > maxdiff( nthread, 0.0 );
    std::vector < std::thread > threads;
    for ( int t = 0; t < nthread; t++ )
    {
        threads.emplace_back( [ &, t ]()
        {
            for ( int r = 0; r < nrepeat; r++ )
            {
                for ( int i = 0; i < ncase; i++ )
                {
                    const int k = ( i + t * 3 ) % ncase;
                    const std::vector < double > out = evaluate_all( nf, alpharad[ k ] );
                    for ( size_t j = 0; j < out.size(); j++ )
                    {
                        const double d = std::abs( out[ j ] - serial[ k ][ j ] );
                        if ( d > maxdiff[ t ] || out.size() != serial[ k ].size() )
                        {
                            maxdiff[ t ] = d;
                        }
                    }
                }
            }
        } );
    }

    for ( size_t t = 0; t < threads.size(); t++ )
    {
        threads[ t ].join();
    }

    double worst = 0.0;
    for ( int t = 0; t < nthread; t++ )
    {
        if ( maxdiff[ t ] > worst )
        {
            worst = maxdiff[ t ];
        }
    }

    // The largest difference from the serial results, which must be exactly zero.
    if ( !compare_values( worst, 0.0, 0.0, 0.0, "Concurrent evaluations against serial" ) ) success = false;

    printf( "\n" );

    return success;
}
