//
// This file is released under the terms of the MIT License as detailed in the
// LICENSE.txt file which accompanies this software.
//

#include "../src/matsolve.h"

#include "test_helpers.h"
#include "test_matsolve.h"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <vector>

namespace
{

// Repeatable values in [ -1, 1 ) with full 53 bit mantissas, so that sums in different orders round differently.
double next_value( unsigned int & state )
{
    state = state * 1664525u + 1013904223u;
    const double high = ( state >> 5 ) / 134217728.0;
    state = state * 1664525u + 1013904223u;
    const double low = ( state >> 6 ) / 67108864.0;
    return 2.0 * ( high + low / 134217728.0 ) - 1.0;
}

void fill( std::vector < double > & v, unsigned int & state )
{
    for ( size_t i = 0; i < v.size(); i++ )
    {
        v[ i ] = next_value( state );
    }
}

// A sum of n products rounds to within gamma_n times the sum of their magnitudes, in any order.
double gamma( const int n )
{
    const double u = 0.5 * DBL_EPSILON;
    return n * u / ( 1.0 - n * u );
}

// W * X in a plain loop.
void naive_multiply_columns( const std::vector < std::vector < double > > & W,
                             const int nrows,
                             const std::vector < double > & X,
                             const int m,
                             std::vector < double > & Z )
{
    const int ncols = static_cast < int >( W[ 0 ].size() );
    Z.assign( nrows * m, 0.0 );
    for ( int c = 0; c < m; c++ )
    {
        for ( int i = 0; i < nrows; i++ )
        {
            double sum = 0.0;
            for ( int j = 0; j < ncols; j++ )
            {
                sum += W[ i ][ j ] * X[ c * ncols + j ];
            }
            Z[ c * nrows + i ] = sum;
        }
    }
}

// W^T * H in a plain loop.
void naive_multiply_transpose_columns( const std::vector < std::vector < double > > & W,
                                       const int nrows,
                                       const std::vector < double > & H,
                                       const int m,
                                       std::vector < double > & G )
{
    const int ncols = static_cast < int >( W[ 0 ].size() );
    G.assign( ncols * m, 0.0 );
    for ( int c = 0; c < m; c++ )
    {
        for ( int j = 0; j < ncols; j++ )
        {
            double sum = 0.0;
            for ( int i = 0; i < nrows; i++ )
            {
                sum += W[ i ][ j ] * H[ c * nrows + i ];
            }
            G[ c * ncols + j ] = sum;
        }
    }
}

// The largest difference between two roundings of W * X, Z and Zref, over its bound: 2 gamma_n times the sum of
// the magnitudes of the terms.
void multiply_columns_error( double & maxratio,
                             const std::vector < std::vector < double > > & W,
                             const int nrows,
                             const std::vector < double > & X,
                             const int m,
                             const std::vector < double > & Z,
                             const std::vector < double > & Zref )
{
    const int ncols = static_cast < int >( W[ 0 ].size() );
    for ( int c = 0; c < m; c++ )
    {
        for ( int i = 0; i < nrows; i++ )
        {
            double scale = 0.0;
            for ( int j = 0; j < ncols; j++ )
            {
                scale += std::abs( W[ i ][ j ] * X[ c * ncols + j ] );
            }
            const double ratio = std::abs( Z[ c * nrows + i ] - Zref[ c * nrows + i ] ) / ( 2.0 * gamma( ncols ) * scale );
            if ( ratio > maxratio )
            {
                maxratio = ratio;
            }
        }
    }
}

// The same for W^T * H.
void multiply_transpose_columns_error( double & maxratio,
                                       const std::vector < std::vector < double > > & W,
                                       const int nrows,
                                       const std::vector < double > & H,
                                       const int m,
                                       const std::vector < double > & G,
                                       const std::vector < double > & Gref )
{
    const int ncols = static_cast < int >( W[ 0 ].size() );
    for ( int c = 0; c < m; c++ )
    {
        for ( int j = 0; j < ncols; j++ )
        {
            double scale = 0.0;
            for ( int i = 0; i < nrows; i++ )
            {
                scale += std::abs( W[ i ][ j ] * H[ c * nrows + i ] );
            }
            const double ratio = std::abs( G[ c * ncols + j ] - Gref[ c * ncols + j ] ) / ( 2.0 * gamma( nrows ) * scale );
            if ( ratio > maxratio )
            {
                maxratio = ratio;
            }
        }
    }
}

} // namespace

bool test_matsolve()
{
    bool success = true;

    const std::vector < int > row_counts = { 1, 2, 3, 5, 6, 8, 13, 48 };
    const std::vector < int > col_counts = { 1, 3, 4, 7, 16, 25, 33 };
    const int max_m = 20;

    unsigned int state = 12345u;
    double maxratio_multiply = 0.0;
    double maxratio_transpose = 0.0;
    double maxratio_multiply_scalar = 0.0;
    double maxratio_transpose_scalar = 0.0;
    double maxratio_simd = 0.0;

    for ( size_t ir = 0; ir < row_counts.size(); ir++ )
    {
        for ( size_t ic = 0; ic < col_counts.size(); ic++ )
        {
            const int nrows = row_counts[ ir ];
            const int ncols = col_counts[ ic ];

            // Two extra rows of W must be left out.
            std::vector < std::vector < double > > W( nrows + 2, std::vector < double > ( ncols ) );
            for ( size_t i = 0; i < W.size(); i++ )
            {
                fill( W[ i ], state );
            }

            for ( int m = 0; m <= max_m; m++ )
            {
                std::vector < double > X( ncols * m );
                std::vector < double > H( nrows * m );
                fill( X, state );
                fill( H, state );

                std::vector < double > Z( nrows * m );
                std::vector < double > G( ncols * m );
                nf::multiply_columns( W, nrows, X.data(), m, Z.data() );
                nf::multiply_transpose_columns( W, nrows, H.data(), m, G.data() );

                std::vector < double > Znaive;
                std::vector < double > Gnaive;
                naive_multiply_columns( W, nrows, X, m, Znaive );
                naive_multiply_transpose_columns( W, nrows, H, m, Gnaive );

                multiply_columns_error( maxratio_multiply, W, nrows, X, m, Z, Znaive );
                multiply_transpose_columns_error( maxratio_transpose, W, nrows, H, m, G, Gnaive );

                // The SIMD products against the scalar products.
                std::vector < double > Zscalar( nrows * m );
                std::vector < double > Gscalar( ncols * m );
                nf::multiply_columns_scalar( W, nrows, X.data(), m, Zscalar.data() );
                nf::multiply_transpose_columns_scalar( W, nrows, H.data(), m, Gscalar.data() );

                multiply_columns_error( maxratio_multiply_scalar, W, nrows, X, m, Zscalar, Znaive );
                multiply_transpose_columns_error( maxratio_transpose_scalar, W, nrows, H, m, Gscalar, Gnaive );

                multiply_columns_error( maxratio_simd, W, nrows, X, m, Z, Zscalar );
                multiply_transpose_columns_error( maxratio_simd, W, nrows, H, m, G, Gscalar );
            }
        }
    }

    // Each error is over its bound, so each tolerance is 1.
    printf( "SIMD: %s\n", nf::simd_instruction_set() );
    if ( !compare_values( maxratio_multiply, 0.0, 0.0, 1.0, "Matrix times columns against a plain loop, error over its bound" ) ) success = false;
    if ( !compare_values( maxratio_transpose, 0.0, 0.0, 1.0, "Matrix transpose times columns against a plain loop, error over its bound" ) ) success = false;

    if ( !compare_values( maxratio_multiply_scalar, 0.0, 0.0, 1.0, "Scalar matrix times columns against a plain loop, error over its bound" ) ) success = false;
    if ( !compare_values( maxratio_transpose_scalar, 0.0, 0.0, 1.0, "Scalar matrix transpose times columns against a plain loop, error over its bound" ) ) success = false;
    if ( !compare_values( maxratio_simd, 0.0, 0.0, 1.0, "SIMD against scalar products, error over its bound" ) ) success = false;

    printf( "\n" );

    return success;
}
