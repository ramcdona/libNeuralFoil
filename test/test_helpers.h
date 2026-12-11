//
// This file is released under the terms of the MIT License as detailed in the
// LICENSE.txt file which accompanies this software.
//

#ifndef TEST_HELPERS_H
#define TEST_HELPERS_H

#include <functional>
#include <string>
#include <vector>

bool compare( double x, double xref, double tol = 1e-12, bool print = false );

bool compare( const std::vector < double > & x, const std::vector < double > & xref, double tol = 1e-12, bool print = false );

bool compare( const std::vector < std::vector < double > > &X, const std::vector < std::vector < double > > &Xref, double tol = 1e-12, bool print = false );

bool compare_values( double x, double xref, double rtol, double atol, const char * name );

bool compare_values( const std::vector < double > & x, const std::vector < double > & xref, double rtol, double atol, const char * name );

bool compare_jacobian( const std::vector < std::vector < double > > & J,
                       const std::vector < std::vector < double > > & Jref,
                       const std::vector < double > & scale,
                       const std::vector < double > & rowtol,
                       const char * name );

bool compare_jacobian( const std::vector < std::vector < double > > & J,
                       const std::vector < std::vector < double > > & Jref,
                       const std::vector < double > & scale,
                       double tol,
                       const char * name );

void central_differences( const std::function < void ( const std::vector < double > &, std::vector < double > & ) > & f,
                          const std::vector < double > & u,
                          const std::vector < double > & scale,
                          double delta,
                          double rtol,
                          const std::vector < double > & atol,
                          std::vector < std::vector < double > > & J,
                          std::vector < double > & rowtol );

std::vector < std::vector < double > > generate_NACA4( double m, double p, double t, int n_points, bool cluster = true );

void write_matlab_plot( const std::vector < std::vector < double > > &orig, const std::vector < std::vector < double > > &recon, const std::string &fname );

void write_matlab( const std::vector < int > &m, const std::string & name );

void write_matlab( const std::vector < double > &m, const std::string & name );

void write_matlab( const std::vector < std::vector < double > > &m, const std::string & name );

#endif //TEST_HELPERS_H
