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

// SIMD instruction set, chosen at compile time.  Define LNF_NO_SIMD to use the scalar products.
#if !defined( LNF_NO_SIMD ) && ( defined( __aarch64__ ) || defined( _M_ARM64 ) )
#define LNF_SIMD_NEON
#include <arm_neon.h>
#elif !defined( LNF_NO_SIMD ) && defined( __AVX2__ ) && ( defined( __FMA__ ) || defined( _MSC_VER ) )
#define LNF_SIMD_AVX2
#include <immintrin.h>
#elif !defined( LNF_NO_SIMD ) && ( defined( __SSE2__ ) || defined( _M_X64 ) || ( defined( _M_IX86_FP ) && _M_IX86_FP >= 2 ) )
#define LNF_SIMD_SSE2
#include <emmintrin.h>
#endif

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

// Each of the m columns of n entries in X, X[ c * n + j ], times P, into Y.  P maps the first n entries among
// themselves.  X and Y must not overlap.
void permute_columns( const signed_permutation & P, const double * X, const int n, const int m, double * Y )
{
    for ( int c = 0; c < m; c++ )
    {
        const double * x = X + c * n;
        double * y = Y + c * n;
        for ( int j = 0; j < n; j++ )
        {
            y[ j ] = P.sign[ j ] * x[ P.index[ j ] ];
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

#if defined( LNF_SIMD_NEON ) || defined( LNF_SIMD_AVX2 ) || defined( LNF_SIMD_SSE2 )

// A vector of VW doubles, NREG vector registers.
#if defined( LNF_SIMD_NEON )

typedef float64x2_t vdouble;
const int VW = 2;
const int NREG = 32;

inline vdouble vzero() { return vdupq_n_f64( 0.0 ); }
inline vdouble vset( const double x ) { return vdupq_n_f64( x ); }
inline vdouble vload( const double * p ) { return vld1q_f64( p ); }
inline void vstore( double * p, const vdouble v ) { vst1q_f64( p, v ); }
inline vdouble vfma( const vdouble acc, const vdouble a, const vdouble b ) { return vfmaq_f64( acc, a, b ); }
inline double vsum( const vdouble v ) { return vgetq_lane_f64( v, 0 ) + vgetq_lane_f64( v, 1 ); }

#elif defined( LNF_SIMD_AVX2 )

typedef __m256d vdouble;
const int VW = 4;
const int NREG = 16;

inline vdouble vzero() { return _mm256_setzero_pd(); }
inline vdouble vset( const double x ) { return _mm256_set1_pd( x ); }
inline vdouble vload( const double * p ) { return _mm256_loadu_pd( p ); }
inline void vstore( double * p, const vdouble v ) { _mm256_storeu_pd( p, v ); }
inline vdouble vfma( const vdouble acc, const vdouble a, const vdouble b ) { return _mm256_fmadd_pd( a, b, acc ); }
inline double vsum( const vdouble v )
{
    const __m128d s = _mm_add_pd( _mm256_castpd256_pd128( v ), _mm256_extractf128_pd( v, 1 ) );
    return _mm_cvtsd_f64( s ) + _mm_cvtsd_f64( _mm_unpackhi_pd( s, s ) );
}

#else

typedef __m128d vdouble;
const int VW = 2;
const int NREG = 16;

inline vdouble vzero() { return _mm_setzero_pd(); }
inline vdouble vset( const double x ) { return _mm_set1_pd( x ); }
inline vdouble vload( const double * p ) { return _mm_loadu_pd( p ); }
inline void vstore( double * p, const vdouble v ) { _mm_storeu_pd( p, v ); }
inline vdouble vfma( const vdouble acc, const vdouble a, const vdouble b ) { return _mm_add_pd( acc, _mm_mul_pd( a, b ) ); }
inline double vsum( const vdouble v ) { return _mm_cvtsd_f64( v ) + _mm_cvtsd_f64( _mm_unpackhi_pd( v, v ) ); }

#endif

// Block size that fits M * B sums, B loaded vectors and one more in the registers, from 1 to 8.
constexpr int simd_block( const int M )
{
    return std::max( 1, std::min( 8, ( NREG - 2 ) / ( M + 1 ) ) );
}

// Z = W * X for M columns.  R rows of W at a time, each sum split over the VW lanes of a vector, give R * M
// vector sums.
template < int M >
void multiply_columns_block_simd( const std::vector < std::vector < double > > & W,
                                  const int nrows,
                                  const double * X,
                                  double * Z )
{
    constexpr int R = simd_block( M );
    const int ncols = static_cast < int >( W[ 0 ].size() );
    const int nv = ncols - ncols % VW;

    int i = 0;
    for ( ; i + R <= nrows; i += R )
    {
        const double * w[ R ];
        for ( int r = 0; r < R; r++ )
        {
            w[ r ] = W[ i + r ].data();
        }

        vdouble acc[ R ][ M ];
        for ( int r = 0; r < R; r++ )
        {
            for ( int c = 0; c < M; c++ )
            {
                acc[ r ][ c ] = vzero();
            }
        }

        for ( int j = 0; j < nv; j += VW )
        {
            vdouble wv[ R ];
            for ( int r = 0; r < R; r++ )
            {
                wv[ r ] = vload( w[ r ] + j );
            }
            for ( int c = 0; c < M; c++ )
            {
                const vdouble xv = vload( X + c * ncols + j );
                for ( int r = 0; r < R; r++ )
                {
                    acc[ r ][ c ] = vfma( acc[ r ][ c ], wv[ r ], xv );
                }
            }
        }

        for ( int r = 0; r < R; r++ )
        {
            for ( int c = 0; c < M; c++ )
            {
                double sum = vsum( acc[ r ][ c ] );
                for ( int j = nv; j < ncols; j++ )
                {
                    sum += w[ r ][ j ] * X[ c * ncols + j ];
                }
                Z[ c * nrows + i + r ] = sum;
            }
        }
    }

    for ( ; i < nrows; i++ )
    {
        const double * w = W[ i ].data();
        vdouble acc[ M ];
        for ( int c = 0; c < M; c++ )
        {
            acc[ c ] = vzero();
        }

        for ( int j = 0; j < nv; j += VW )
        {
            const vdouble wv = vload( w + j );
            for ( int c = 0; c < M; c++ )
            {
                acc[ c ] = vfma( acc[ c ], wv, vload( X + c * ncols + j ) );
            }
        }

        for ( int c = 0; c < M; c++ )
        {
            double sum = vsum( acc[ c ] );
            for ( int j = nv; j < ncols; j++ )
            {
                sum += w[ j ] * X[ c * ncols + j ];
            }
            Z[ c * nrows + i ] = sum;
        }
    }
}

// G = W^T * H for M columns.  A sum of rows of W, K vectors of columns of W at a time, gives K * M vector sums.
// Each sum runs over i in order.
template < int M >
void multiply_transpose_columns_block_simd( const std::vector < std::vector < double > > & W,
                                            const int nrows,
                                            const double * H,
                                            double * G )
{
    constexpr int K = simd_block( M );
    constexpr int L = K * VW;
    const int ncols = static_cast < int >( W[ 0 ].size() );

    int j = 0;
    for ( ; j + L <= ncols; j += L )
    {
        vdouble acc[ M ][ K ];
        for ( int c = 0; c < M; c++ )
        {
            for ( int k = 0; k < K; k++ )
            {
                acc[ c ][ k ] = vzero();
            }
        }

        for ( int i = 0; i < nrows; i++ )
        {
            const double * w = W[ i ].data() + j;
            vdouble wv[ K ];
            for ( int k = 0; k < K; k++ )
            {
                wv[ k ] = vload( w + k * VW );
            }
            for ( int c = 0; c < M; c++ )
            {
                const vdouble hv = vset( H[ c * nrows + i ] );
                for ( int k = 0; k < K; k++ )
                {
                    acc[ c ][ k ] = vfma( acc[ c ][ k ], wv[ k ], hv );
                }
            }
        }

        for ( int c = 0; c < M; c++ )
        {
            for ( int k = 0; k < K; k++ )
            {
                vstore( G + c * ncols + j + k * VW, acc[ c ][ k ] );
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

void multiply_columns_simd( const std::vector < std::vector < double > > & W,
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
            case 1: multiply_columns_block_simd < 1 >( W, nrows, x, z ); break;
            case 2: multiply_columns_block_simd < 2 >( W, nrows, x, z ); break;
            case 3: multiply_columns_block_simd < 3 >( W, nrows, x, z ); break;
            case 4: multiply_columns_block_simd < 4 >( W, nrows, x, z ); break;
            case 5: multiply_columns_block_simd < 5 >( W, nrows, x, z ); break;
            case 6: multiply_columns_block_simd < 6 >( W, nrows, x, z ); break;
            case 7: multiply_columns_block_simd < 7 >( W, nrows, x, z ); break;
            default: multiply_columns_block_simd < 8 >( W, nrows, x, z ); break;
        }
    }
}

void multiply_transpose_columns_simd( const std::vector < std::vector < double > > & W,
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
            case 1: multiply_transpose_columns_block_simd < 1 >( W, nrows, h, g ); break;
            case 2: multiply_transpose_columns_block_simd < 2 >( W, nrows, h, g ); break;
            case 3: multiply_transpose_columns_block_simd < 3 >( W, nrows, h, g ); break;
            case 4: multiply_transpose_columns_block_simd < 4 >( W, nrows, h, g ); break;
            case 5: multiply_transpose_columns_block_simd < 5 >( W, nrows, h, g ); break;
            case 6: multiply_transpose_columns_block_simd < 6 >( W, nrows, h, g ); break;
            case 7: multiply_transpose_columns_block_simd < 7 >( W, nrows, h, g ); break;
            default: multiply_transpose_columns_block_simd < 8 >( W, nrows, h, g ); break;
        }
    }
}

#endif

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
#if defined( LNF_SIMD_NEON ) || defined( LNF_SIMD_AVX2 ) || defined( LNF_SIMD_SSE2 )
    multiply_columns_simd( W, nrows, X, m, Z );
#else
    multiply_columns_scalar( W, nrows, X, m, Z );
#endif
}

void multiply_transpose_columns( const std::vector < std::vector < double > > & W,
                                 const int nrows,
                                 const double * H,
                                 const int m,
                                 double * G )
{
#if defined( LNF_SIMD_NEON ) || defined( LNF_SIMD_AVX2 ) || defined( LNF_SIMD_SSE2 )
    multiply_transpose_columns_simd( W, nrows, H, m, G );
#else
    multiply_transpose_columns_scalar( W, nrows, H, m, G );
#endif
}

const char * simd_instruction_set()
{
#if defined( LNF_SIMD_NEON )
    return "NEON";
#elif defined( LNF_SIMD_AVX2 )
    return "AVX2";
#elif defined( LNF_SIMD_SSE2 )
    return "SSE2";
#else
    return "scalar";
#endif
}

} // namespace nf
