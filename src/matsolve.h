//
// This file is released under the terms of the MIT License as detailed in the
// LICENSE.txt file which accompanies this software.
//

#ifndef MATSOLVE_H
#define MATSOLVE_H

#include <vector>

namespace nf
{

void form_normal_equations( std::vector < std::vector < double > > &ATA, std::vector < double > &ATb, const std::vector < std::vector < double > > &A, const std::vector < double > &b );
bool solve_linear_system( std::vector < double > &x, std::vector < std::vector < double > > &A, std::vector < double > &b );
void solve_least_squares( std::vector < double > &x, const std::vector < std::vector < double > > &A, const std::vector < double > &b );

void quadratic_critical_point( double & xcrit, double & ycrit, double x0, double y0, double y1, double x2, double y2 );
double quadratic_eval( double x, double x0, double y0, double y1, double x2, double y2 );

// Entry i of P x is sign[ i ] * x[ index[ i ] ].
struct signed_permutation
{
    std::vector < int > index;
    std::vector < double > sign;
};

void permute( const signed_permutation & P, const std::vector < double > & x, std::vector < double > & y );

void permute_rows( const signed_permutation & P, const std::vector < std::vector < double > > & A, std::vector < std::vector < double > > & B );

void permute_columns( const signed_permutation & P, const std::vector < std::vector < double > > & A, std::vector < std::vector < double > > & B );

void permute_columns( const signed_permutation & P, const double * X, int n, int m, double * Y );

void multiply( const std::vector < std::vector < double > > & A, std::vector < double > & B, std::vector < double > & C );

void multiply( const std::vector < std::vector < double > > & A, const std::vector < std::vector < double > > & B, std::vector < std::vector < double > > & C );

void plus_equals( std::vector < double > & v, const std::vector < double > & u, double s );

// Products of a row-major weight matrix W with a block of m column vectors.  Each column is contiguous: column c of
// X is X[ c * ncols ... c * ncols + ncols - 1 ], where ncols is the length of a row of W.  Only the first nrows rows
// of W take part.  Each row of W is read once for up to 8 columns.

// Z = W * X, Z[ c * nrows + i ].
void multiply_columns( const std::vector < std::vector < double > > & W, int nrows, const double * X, int m, double * Z );

// G = W^T * H, H[ c * nrows + i ] and G[ c * ncols + j ].
void multiply_transpose_columns( const std::vector < std::vector < double > > & W, int nrows, const double * H, int m, double * G );

// Scalar versions of the above.
void multiply_columns_scalar( const std::vector < std::vector < double > > & W, int nrows, const double * X, int m, double * Z );
void multiply_transpose_columns_scalar( const std::vector < std::vector < double > > & W, int nrows, const double * H, int m, double * G );

// The SIMD instruction set the products use: "NEON", "AVX2" (with FMA) or "SSE2" when the compiler builds for it,
// "scalar" otherwise or when LNF_NO_SIMD is defined.
const char * simd_instruction_set();

} // namespace nf
#endif //MATSOLVE_H
