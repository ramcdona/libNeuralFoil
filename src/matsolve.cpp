//
// This file is released under the terms of the MIT License as detailed in the
// LICENSE.txt file which accompanies this software.
//

#define _USE_MATH_DEFINES
#include <cmath>

#include "matsolve.h"

#include <stdexcept>
#include <vector>

#include <algorithm>  // for std::swap

namespace nf
{

// Form normal equations for least squares
void form_normal_equations( std::vector < std::vector < double > > &ATA, std::vector < double > &ATb, const std::vector < std::vector < double > > &A, const std::vector < double > &b )
{
    int m = ( int )A.size();
    if ( m == 0 )
    {
        ATA.clear();
        ATb.clear();
        return;
    }
    int n = ( int )A[ 0 ].size();

    ATA.assign( n, std::vector<double>( n, 0.0 ) );
    ATb.assign( n, 0.0 );

    for ( int i = 0; i < m; ++i )
        {
        for ( int j = 0; j < n; ++j )
        {
            ATb[ j ] += A[ i ][ j ] * b[ i ];
            for ( int k = 0; k < n; ++k )
            {
                ATA[ j ][ k ] += A[ i ][ j ] * A[ i ][ k ];
            }
        }
    }
}

// Solve generic linear system A x = b
bool solve_linear_system( std::vector < double > &x, std::vector < std::vector < double > > &A, std::vector < double > &b )
{
    int n = ( int )A.size();
    if ( n == 0 )
    {
        x.clear();
        return false;
    }

    const double EPS = 1e-15;

    // Forward elimination with partial pivoting
    for ( int col = 0; col < n; ++col )
    {
        // pivot search
        int pivot = col;
        double maxv = std::fabs( A[ col ][ col ] );
        for ( int r = col + 1; r < n; ++r )
        {
            double v = std::fabs( A[ r ][ col ] );
            if ( v > maxv )
            {
                maxv = v;
                pivot = r;
            }
        }

        // swap pivot row
        if ( pivot != col )
        {
            std::swap( A[ pivot ], A[ col ] );
            std::swap( b[ pivot ], b[ col ] );
        }

        // avoid singularities
        if ( std::fabs( A[ col ][ col ] ) < EPS )
        {
            A[ col ][ col ] = ( A[ col ][ col ] >= 0.0 ) ? EPS : -EPS;
        }

        // normalize pivot row
        double piv = A[ col ][ col ];
        for ( int j = col; j < n; ++j )
        {
            A[ col ][ j ] /= piv;
        }
        b[ col ] /= piv;

        // eliminate below
        for ( int r = col + 1; r < n; ++r )
        {
            double f = A[ r ][ col ];
            if ( f == 0.0 )
            {
                continue;
            }
            for ( int j = col; j < n; ++j )
            {
                A[ r ][ j ] -= f * A[ col ][ j ];
            }
            b[ r ] -= f * b[ col ];
        }
    }

    // back substitution
    x.assign( n, 0.0 );
    for ( int i = n - 1; i >= 0; --i )
    {
        double s = b[ i ];
        for ( int j = i + 1; j < n; ++j )
        {
            s -= A[ i ][ j ] * x[ j ];
        }
        x[ i ] = s; // pivot row normalized to 1
    }

    return true;
}

// Solve min ||A x - b|| with A ( m x n ), b ( m )
// returns x ( n ). Uses normal equations ATA x = ATb with pivoting Gaussian elimination.
void solve_least_squares( std::vector < double > &x, const std::vector < std::vector < double > > &A, const std::vector < double > &b )
{
    std::vector < std::vector < double > > ATA;
    std::vector < double > ATb;

    form_normal_equations( ATA, ATb, A, b );
    solve_linear_system( x, ATA, ATb );
}

// Fits a quadratic to (x0, y0), (0, y1), (x2, y2), finds the critical point (max/min), and returns (xcrit, ycrit)
void quadratic_critical_point( double & xcrit, double & ycrit, double x0, double y0, double y1, double x2, double y2 )
{
    const double D = x0 * x2 * ( x0 - x2 );
    const double d0 = y0 - y1;
    const double d2 = y2 - y1;

    const double a = ( x2 * d0 - x0 * d2 ) / D;
    const double b = ( x0 * x0 * d2 - x2 * x2 * d0 ) / D;
    const double c = y1;

    // Critical point (vertex)
    xcrit = -b / ( 2.0 * a );
    ycrit = c - ( b * b ) / ( 4.0 * a );
}

// Fits a quadratic to (x0, y0), (0, y1), (x2, y2), evaluates y(x)
double quadratic_eval( double x, double x0, double y0, double y1, double x2, double y2 )
{
    const double D = x0 * x2 * ( x0 - x2 );
    const double d0 = y0 - y1;
    const double d2 = y2 - y1;

    const double a = ( x2 * d0 - x0 * d2 ) / D;
    const double b = ( x0 * x0 * d2 - x2 * x2 * d0 ) / D;
    const double c = y1;

    return a * x * x + b * x + c;
}

// y = P x over the first x.size() entries, which P maps among themselves.
void permute( const signed_permutation & P, const std::vector < double > & x, std::vector < double > & y )
{
    const size_t n = x.size();
    y.resize( n );
    for ( size_t i = 0; i < n; i++ )
    {
        y[ i ] = P.sign[ i ] * x[ P.index[ i ] ];
    }
}

// Each row of B is P times that row of A.
void permute_rows( const signed_permutation & P, const std::vector < std::vector < double > > & A, std::vector < std::vector < double > > & B )
{
    B.resize( A.size() );
    for ( size_t i = 0; i < A.size(); i++ )
    {
        permute( P, A[ i ], B[ i ] );
    }
}

// Each column of B is P times that column of A, over the first A.size() rows.
void permute_columns( const signed_permutation & P, const std::vector < std::vector < double > > & A, std::vector < std::vector < double > > & B )
{
    const size_t n = A.size();
    B.resize( n );
    for ( size_t i = 0; i < n; i++ )
    {
        const std::vector < double > & a = A[ P.index[ i ] ];
        const double s = P.sign[ i ];
        B[ i ].resize( a.size() );
        for ( size_t k = 0; k < a.size(); k++ )
        {
            B[ i ][ k ] = s * a[ k ];
        }
    }
}

void multiply( const std::vector < std::vector < double > > & A, std::vector < double > & B, std::vector < double > & C )
{
    const size_t aRows = A.size();
    const size_t aCols = A[0].size();

    const size_t bRows = B.size();

    if ( aCols != bRows )
        throw std::invalid_argument("Incompatible matrix dimensions for multiplication");

    C.clear();
    C.resize( aRows, 0.0 );

    for ( int i = 0; i < aRows; ++i )
    {
        for ( int k = 0; k < aCols; ++k )
        {
            C[ i ] += A[ i ][ k ] * B[ k ];
        }
    }
}

void multiply( const std::vector < std::vector < double > > & A, const std::vector < std::vector < double > > & B, std::vector < std::vector < double > > & C )
{
    const size_t aRows = A.size();
    const size_t aCols = A[ 0 ].size();
    const size_t bCols = B[ 0 ].size();

    C.assign( aRows, std::vector < double > ( bCols, 0.0 ) );

    for ( size_t i = 0; i < aRows; ++i )
    {
        for ( size_t k = 0; k < aCols; ++k )
        {
            for ( size_t j = 0; j < bCols; ++j )
            {
                C[ i ][ j ] += A[ i ][ k ] * B[ k ][ j ];
            }
        }
    }
}

// v += u * s   where v, u are vectors and s is scalar
void plus_equals( std::vector < double > & v, const std::vector < double > & u, const double s )
{
    const size_t n = v.size();
    for ( size_t i = 0; i < n; i++ )
    {
        v[ i ] += s * u[ i ];
    }
}

namespace
{

// Z = W * X for M columns.  R rows of W at a time give R * M independent sums.  Each sum runs over j in order.
template < int M, int R >
void multiply_columns_block( const std::vector < std::vector < double > > & W,
                             const int nrows,
                             const double * X,
                             double * Z )
{
    const int ncols = static_cast < int >( W[ 0 ].size() );

    int i = 0;
    for ( ; i + R <= nrows; i += R )
    {
        const double * w[ R ];
        for ( int r = 0; r < R; r++ )
        {
            w[ r ] = W[ i + r ].data();
        }

        double acc[ R ][ M ] = {};
        for ( int j = 0; j < ncols; j++ )
        {
            for ( int c = 0; c < M; c++ )
            {
                const double x = X[ c * ncols + j ];
                for ( int r = 0; r < R; r++ )
                {
                    acc[ r ][ c ] += w[ r ][ j ] * x;
                }
            }
        }

        for ( int r = 0; r < R; r++ )
        {
            for ( int c = 0; c < M; c++ )
            {
                Z[ c * nrows + i + r ] = acc[ r ][ c ];
            }
        }
    }

    for ( ; i < nrows; i++ )
    {
        const double * w = W[ i ].data();
        double acc[ M ] = {};
        for ( int j = 0; j < ncols; j++ )
        {
            for ( int c = 0; c < M; c++ )
            {
                acc[ c ] += w[ j ] * X[ c * ncols + j ];
            }
        }
        for ( int c = 0; c < M; c++ )
        {
            Z[ c * nrows + i ] = acc[ c ];
        }
    }
}

// G = W^T * H for M columns.  A sum of rows of W, L columns of W at a time, gives L * M independent sums.  Each
// sum runs over i in order.
template < int M, int L >
void multiply_transpose_columns_block( const std::vector < std::vector < double > > & W,
                                       const int nrows,
                                       const double * H,
                                       double * G )
{
    const int ncols = static_cast < int >( W[ 0 ].size() );

    int j = 0;
    for ( ; j + L <= ncols; j += L )
    {
        double acc[ M ][ L ] = {};
        for ( int i = 0; i < nrows; i++ )
        {
            const double * w = W[ i ].data() + j;
            for ( int c = 0; c < M; c++ )
            {
                const double h = H[ c * nrows + i ];
                for ( int l = 0; l < L; l++ )
                {
                    acc[ c ][ l ] += w[ l ] * h;
                }
            }
        }
        for ( int c = 0; c < M; c++ )
        {
            for ( int l = 0; l < L; l++ )
            {
                G[ c * ncols + j + l ] = acc[ c ][ l ];
            }
        }
    }

    for ( ; j < ncols; j++ )
    {
        double acc[ M ] = {};
        for ( int i = 0; i < nrows; i++ )
        {
            const double w = W[ i ][ j ];
            for ( int c = 0; c < M; c++ )
            {
                acc[ c ] += w * H[ c * nrows + i ];
            }
        }
        for ( int c = 0; c < M; c++ )
        {
            G[ c * ncols + j ] = acc[ c ];
        }
    }
}

} // namespace

// The block shapes keep 8 to 18 sums in registers.
void multiply_columns_scalar( const std::vector < std::vector < double > > & W,
                              const int nrows,
                              const double * X,
                              const int m,
                              double * Z )
{
    const int ncols = static_cast < int >( W[ 0 ].size() );

    for ( int c0 = 0; c0 < m; c0 += 8 )
    {
        const double * x = X + c0 * ncols;
        double * z = Z + c0 * nrows;
        switch ( std::min( 8, m - c0 ) )
        {
            case 1: multiply_columns_block < 1, 8 >( W, nrows, x, z ); break;
            case 2: multiply_columns_block < 2, 8 >( W, nrows, x, z ); break;
            case 3: multiply_columns_block < 3, 4 >( W, nrows, x, z ); break;
            case 4: multiply_columns_block < 4, 4 >( W, nrows, x, z ); break;
            case 5: multiply_columns_block < 5, 3 >( W, nrows, x, z ); break;
            case 6: multiply_columns_block < 6, 3 >( W, nrows, x, z ); break;
            case 7: multiply_columns_block < 7, 2 >( W, nrows, x, z ); break;
            default: multiply_columns_block < 8, 2 >( W, nrows, x, z ); break;
        }
    }
}

// The block shapes keep 12 to 16 sums in registers.
void multiply_transpose_columns_scalar( const std::vector < std::vector < double > > & W,
                                        const int nrows,
                                        const double * H,
                                        const int m,
                                        double * G )
{
    const int ncols = static_cast < int >( W[ 0 ].size() );

    for ( int c0 = 0; c0 < m; c0 += 8 )
    {
        const double * h = H + c0 * nrows;
        double * g = G + c0 * ncols;
        switch ( std::min( 8, m - c0 ) )
        {
            case 1: multiply_transpose_columns_block < 1, 16 >( W, nrows, h, g ); break;
            case 2: multiply_transpose_columns_block < 2, 8 >( W, nrows, h, g ); break;
            case 3: multiply_transpose_columns_block < 3, 4 >( W, nrows, h, g ); break;
            case 4: multiply_transpose_columns_block < 4, 4 >( W, nrows, h, g ); break;
            case 5: multiply_transpose_columns_block < 5, 2 >( W, nrows, h, g ); break;
            case 6: multiply_transpose_columns_block < 6, 2 >( W, nrows, h, g ); break;
            case 7: multiply_transpose_columns_block < 7, 2 >( W, nrows, h, g ); break;
            default: multiply_transpose_columns_block < 8, 2 >( W, nrows, h, g ); break;
        }
    }
}

void multiply_columns( const std::vector < std::vector < double > > & W,
                       const int nrows,
                       const double * X,
                       const int m,
                       double * Z )
{
    multiply_columns_scalar( W, nrows, X, m, Z );
}

void multiply_transpose_columns( const std::vector < std::vector < double > > & W,
                                 const int nrows,
                                 const double * H,
                                 const int m,
                                 double * G )
{
    multiply_transpose_columns_scalar( W, nrows, H, m, G );
}

} // namespace nf
