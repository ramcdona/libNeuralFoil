//
// This file is released under the terms of the MIT License as detailed in the
// LICENSE.txt file which accompanies this software.
//

#define _USE_MATH_DEFINES
#include <cmath>

#include "test_helpers.h"

#include <cstdio>
#include <vector>
#include <fstream>
#include <iostream>

bool compare( const double x, const double xref, double tol, const bool print )
{
    bool success = true;

    const double err = std::abs( xref - x );

    if ( print )
    {
        printf( "%g %g %g\n", xref, x, err );
    }

    if ( err > tol )
    {
        success = false;
    }

    printf( "abserr: %g\n", err );

    return success;
}

bool compare( const std::vector < double > & x, const std::vector < double > & xref, double tol, bool print )
{
    bool success = true;

    if ( x.size() != xref.size() )
    {
        printf( "size mismatch\n" );
        return false;
    }

    double maxabserr = 0;
    for( size_t i = 0; i < xref.size(); i++ )
    {
        const double err = std::abs( xref[i] - x[i] );
        if( err > maxabserr )
        {
            maxabserr = err;
        }

        if ( print )
        {
            printf( "%zu %g %g %g\n", i, xref[i], x[i], err );
        }
    }

    if ( maxabserr > tol )
    {
        success = false;
    }

    printf( "maxabserr: %g\n", maxabserr );

    return success;
}


bool compare( const std::vector<std::vector<double>> &X, const std::vector<std::vector<double>> &Xref, double tol, bool print )
{
    bool success = true;

    if ( X.size() != Xref.size() )
    {
        printf( "row size mismatch: %zu vs %zu\n", X.size(), Xref.size() );
        return false;
    }
    if ( !X.empty() && X[0].size() != Xref[0].size() )
    {
        printf( "column size mismatch: %zu vs %zu\n", X[0].size(), Xref[0].size() );
        return false;
    }

    const size_t nrows = Xref.size();
    const size_t ncols = nrows > 0 ? Xref[0].size() : 0;

    double maxabserr = 0.0;

    // --- Elementwise comparison ---
    for ( size_t i = 0; i < nrows; ++i )
    {
        for ( size_t j = 0; j < ncols; ++j )
        {
            const double err = std::abs( Xref[i][j] - X[i][j] );
            if ( err > maxabserr )
            {
                maxabserr = err;
            }

            if ( print && err > tol )
            {
                printf("(%zu,%zu) %g %g %g\n", i, j, Xref[i][j], X[i][j], err);
            }
        }
    }

    if ( maxabserr > tol )
    {
        success = false;
    }

    printf( "maxabserr: %g\n", maxabserr );
    return success;
}

// Passes when every |x - xref| <= atol + rtol * |xref|.  atol only matters for entries near zero.
bool compare_values( const std::vector < double > & x, const std::vector < double > & xref, double rtol, double atol, const char * name )
{
    if ( x.size() != xref.size() )
    {
        printf( "%s: size mismatch %zu vs %zu\n", name, x.size(), xref.size() );
        return false;
    }

    // The worst entry has the largest error over its tolerance.
    size_t iworst = 0;
    double ratio_worst = 0.0;
    double relerr_max = 0.0;
    for ( size_t i = 0; i < xref.size(); i++ )
    {
        const double err = std::abs( x[ i ] - xref[ i ] );
        const double tol = atol + rtol * std::abs( xref[ i ] );

        // An entry that is not finite fails.
        double ratio = 0.0;
        if ( !std::isfinite( x[ i ] ) || !std::isfinite( xref[ i ] ) )
        {
            ratio = HUGE_VAL;
        }
        else if ( err > 0.0 )
        {
            ratio = err / tol;
        }
        if ( ratio > ratio_worst )
        {
            ratio_worst = ratio;
            iworst = i;
        }

        if ( xref[ i ] != 0.0 && err / std::abs( xref[ i ] ) > relerr_max )
        {
            relerr_max = err / std::abs( xref[ i ] );
        }
    }

    bool success = true;
    const char * result = "";
    if ( ratio_worst > 1.0 )
    {
        success = false;
        result = "  FAIL";
    }

    if ( xref.empty() )
    {
        printf( "%s: empty\n", name );
    }
    else
    {
        printf( "%s: rtol %.1e atol %.1e; max relerr %.2e; worst [%zu] %.17g vs %.17g, err %.2e, %.3f of its tol%s\n",
                name, rtol, atol, relerr_max, iworst, x[ iworst ], xref[ iworst ],
                std::abs( x[ iworst ] - xref[ iworst ] ), ratio_worst, result );
    }

    return success;
}

bool compare_values( const double x, const double xref, double rtol, double atol, const char * name )
{
    return compare_values( std::vector < double > { x }, std::vector < double > { xref }, rtol, atol, name );
}

// Compares J with Jref after scaling column j by scale[ j ], each row relative to its largest scaled entry of
// Jref.  A row of Jref that is all zero is compared absolutely.  Row i passes when its largest error is at
// most rowtol[ i ].
bool compare_jacobian( const std::vector < std::vector < double > > & J,
                       const std::vector < std::vector < double > > & Jref,
                       const std::vector < double > & scale,
                       const std::vector < double > & rowtol,
                       const char * name )
{
    if ( J.size() != Jref.size() || rowtol.size() != Jref.size() )
    {
        printf( "%s: row count mismatch %zu vs %zu\n", name, J.size(), Jref.size() );
        return false;
    }

    size_t iworst = 0;
    size_t jworst = 0;
    double err_worst = 0.0;
    double ratio_worst = 0.0;
    double err_max = 0.0;
    double tol_max = 0.0;

    for ( size_t i = 0; i < Jref.size(); i++ )
    {
        if ( J[ i ].size() != scale.size() || Jref[ i ].size() != scale.size() )
        {
            printf( "%s: column count mismatch in row %zu\n", name, i );
            return false;
        }

        double rowmax = 0.0;
        for ( size_t j = 0; j < scale.size(); j++ )
        {
            const double s = std::abs( scale[ j ] * Jref[ i ][ j ] );
            if ( s > rowmax )
            {
                rowmax = s;
            }
        }
        if ( rowmax == 0.0 )
        {
            rowmax = 1.0;
        }

        if ( rowtol[ i ] > tol_max )
        {
            tol_max = rowtol[ i ];
        }

        for ( size_t j = 0; j < scale.size(); j++ )
        {
            const double err = std::abs( scale[ j ] * ( J[ i ][ j ] - Jref[ i ][ j ] ) ) / rowmax;

            // An entry, a row scale or a tolerance that is not finite fails.
            double ratio = 0.0;
            if ( !std::isfinite( J[ i ][ j ] ) || !std::isfinite( Jref[ i ][ j ] ) || !std::isfinite( rowmax ) ||
                 !std::isfinite( rowtol[ i ] ) )
            {
                ratio = HUGE_VAL;
            }
            else if ( err > 0.0 )
            {
                ratio = err / rowtol[ i ];
            }
            if ( ratio > ratio_worst )
            {
                ratio_worst = ratio;
                err_worst = err;
                iworst = i;
                jworst = j;
            }
            if ( err > err_max )
            {
                err_max = err;
            }
        }
    }

    bool success = true;
    const char * result = "";
    if ( ratio_worst > 1.0 )
    {
        success = false;
        result = "  FAIL";
    }

    printf( "%s: max err %.2e, max tol %.2e; worst (%zu,%zu) err %.2e tol %.2e, %.3f of its tol%s\n",
            name, err_max, tol_max, iworst, jworst, err_worst, rowtol[ iworst ], ratio_worst, result );

    return success;
}

bool compare_jacobian( const std::vector < std::vector < double > > & J,
                       const std::vector < std::vector < double > > & Jref,
                       const std::vector < double > & scale,
                       double tol,
                       const char * name )
{
    return compare_jacobian( J, Jref, scale, std::vector < double > ( Jref.size(), tol ), name );
}

// Central differences of f with the step delta * scale[ j ] in input j.  rowtol returns the error estimate of
// each row, relative to its largest scaled entry as compare_jacobian measures it.  The truncation error of a
// central difference is h^2 f''' / 6; the change from step h to step 2 h is 3 times that.  The rounding error
// is e / h, where f is accurate to e = atol[ i ] + rtol * |f[ i ]|.
void central_differences( const std::function < void ( const std::vector < double > &, std::vector < double > & ) > & f,
                          const std::vector < double > & u,
                          const std::vector < double > & scale,
                          double delta,
                          double rtol,
                          const std::vector < double > & atol,
                          std::vector < std::vector < double > > & J,
                          std::vector < double > & rowtol )
{
    const size_t n = u.size();

    std::vector < double > y0;
    f( u, y0 );
    const size_t nout = y0.size();

    J.assign( nout, std::vector < double > ( n, 0.0 ) );
    std::vector < std::vector < double > > J2( nout, std::vector < double > ( n, 0.0 ) );

    std::vector < double > up;
    std::vector < double > um;
    std::vector < double > yp;
    std::vector < double > ym;
    for ( size_t j = 0; j < n; j++ )
    {
        for ( int k = 1; k <= 2; k++ )
        {
            up = u;
            um = u;
            up[ j ] += k * delta * scale[ j ];
            um[ j ] -= k * delta * scale[ j ];
            f( up, yp );
            f( um, ym );

            for ( size_t i = 0; i < nout; i++ )
            {
                const double d = ( yp[ i ] - ym[ i ] ) / ( up[ j ] - um[ j ] );
                if ( k == 1 )
                {
                    J[ i ][ j ] = d;
                }
                else
                {
                    J2[ i ][ j ] = d;
                }
            }
        }
    }

    rowtol.assign( nout, 0.0 );
    for ( size_t i = 0; i < nout; i++ )
    {
        double rowmax = 0.0;
        double est = 0.0;
        for ( size_t j = 0; j < n; j++ )
        {
            const double s = std::abs( scale[ j ] * J[ i ][ j ] );
            if ( s > rowmax )
            {
                rowmax = s;
            }
            const double e = std::abs( scale[ j ] * ( J2[ i ][ j ] - J[ i ][ j ] ) );
            if ( e > est )
            {
                est = e;
            }
        }
        est += ( atol[ i ] + rtol * std::abs( y0[ i ] ) ) / delta;

        if ( rowmax == 0.0 )
        {
            rowmax = 1.0;
        }
        rowtol[ i ] = est / rowmax;
    }
}

std::vector < std::vector < double > > generate_NACA4( double m, double p, double t, int n_points, bool cluster )
{
    // returns 2*n_points x 2 coordinates: upper reversed ( TE->LE ) then lower ( LE->TE )
    if ( n_points < 2 ) throw std::runtime_error( "n_points must be >=2" );

    std::vector < double > x( n_points );
    if ( cluster )
    {
        std::vector < double > beta( n_points );
        for ( int i = 0; i < n_points; ++i )
        {
            beta[ i ] = double( i ) * M_PI / double( n_points - 1 );
        }

        for ( int i = 0; i < n_points; ++i )
        {
            x[ i ] = 0.5 * ( 1.0 - std::cos( beta[ i ] ) ); // cosine spacing 0..1
        }
    }
    else
    {
        for ( int i = 0; i < n_points; ++i )
        {
            x[ i ] = double( i ) / double( n_points - 1 );
        }
    }

    std::vector < double > y_c( n_points ), dyc_dx( n_points ), y_t( n_points ), theta( n_points );
    for ( int i = 0; i < n_points; ++i )
    {
        double xi = x[ i ];
        if ( xi < p && p > 0.0 )
        {
            y_c[ i ] = ( m / ( p * p ) ) * ( 2.0 * p * xi - xi * xi );
            dyc_dx[ i ] = ( 2.0 * m / ( p * p ) ) * ( p - xi );
        }
        else if ( p > 0.0 )
        {
            y_c[ i ] = ( m / ( ( 1 - p ) * ( 1 - p ) ) ) * ( ( 1 - 2 * p ) + 2 * p * xi - xi * xi );
            dyc_dx[ i ] = ( 2.0 * m / ( ( 1 - p ) * ( 1 - p ) ) ) * ( p - xi );
        }
        else
        {
            y_c[ i ] = 0.0;
            dyc_dx[ i ] = 0.0;
        }
        y_t[ i ] = 5.0 * t * ( 0.2969 * std::sqrt( xi )
                              - 0.1260 * xi
                              - 0.3516 * xi * xi
                              + 0.2843 * xi * xi * xi
                              - 0.1015 * xi * xi * xi * xi );
        theta[ i ] = std::atan( dyc_dx[ i ] );
    }

    std::vector < std::vector < double > > upper( n_points, std::vector < double >( 2 ) );
    std::vector < std::vector < double > > lower( n_points, std::vector < double >( 2 ) );
    for ( int i = 0; i < n_points; ++i )
    {
        upper[ i ][ 0 ] = x[ i ] - y_t[ i ] * std::sin( theta[ i ] );
        upper[ i ][ 1 ] = y_c[ i ] + y_t[ i ] * std::cos( theta[ i ] );
        lower[ i ][ 0 ] = x[ i ] + y_t[ i ] * std::sin( theta[ i ] );
        lower[ i ][ 1 ] = y_c[ i ] - y_t[ i ] * std::cos( theta[ i ] );
    }

    std::vector < std::vector < double > > coords( 2 * n_points - 1, std::vector < double >( 2 ) );
    // upper reversed: TE -> LE
    for ( int i = 0; i < n_points; ++i )
    {
        coords[ i ][ 0 ] = upper[ n_points - 1 - i ][ 0 ];
        coords[ i ][ 1 ] = upper[ n_points - 1 - i ][ 1 ];
    }
    // lower LE -> TE
    for ( int i = 0; i < n_points - 1; ++i )
    {
        coords[ n_points + i ][ 0 ] = lower[ i + 1 ][ 0 ];
        coords[ n_points + i ][ 1 ] = lower[ i + 1 ][ 1 ];
    }
    return coords;
}

void write_matlab_plot( const std::vector < std::vector < double > > &orig, const std::vector < std::vector < double > > &recon, const std::string &fname )
{
    std::ofstream f( fname );
    f << "% Auto-generated MATLAB script\n";
    f << "orig = [\n";
    for ( auto &p: orig ) f << p[ 0 ] << " " << p[ 1 ] << ";\n";
    f << "];\n";
    f << "recon = [\n";
    for ( auto &p: recon ) f << p[ 0 ] << " " << p[ 1 ] << ";\n";
    f << "];\n";

    f << "figure( 1 ); hold on; grid on;\n";
    f << "plot( orig( :,1 ), orig( :,2 ), 'b.-', 'DisplayName','Original' );\n";
    f << "plot( recon( :,1 ), recon( :,2 ), 'r.-', 'DisplayName','Reconstructed' );\n";
    f << "axis equal; xlabel( 'x' ); ylabel( 'y' ); legend show;\n";
    f << "title( 'Original vs Reconstructed Airfoil' );\n";

    f.close();
}

void write_matlab( const std::vector < int > &m, const std::string & name )
{
    printf( "%s = [", name.c_str() );

    for ( int i = 0; i < m.size(); i++ )
    {
        printf( "%d ", m[ i ] );
    }
    printf( "];\n" );
}

void write_matlab( const std::vector < double > &m, const std::string & name )
{
    printf( "%s = [", name.c_str() );

    for ( int i = 0; i < m.size(); i++ )
    {
        printf( "%.16g ", m[ i ] );
    }
    printf( "];\n" );
}

void write_matlab( const std::vector < std::vector < double > > &m, const std::string & name )
{
    printf( "%s = [", name.c_str() );

    int ni = m.size();
    for ( int i = 0; i < ni; i++ )
    {
        int n = m[ i ].size();
        for ( int j = 0; j < n - 1; j++ )
        {
            printf( "%.16g ", m[ i ][ j ] );
        }

        if ( i < ni - 1 )
        {
            printf( "%.16g;", m[ i ][ n - 1 ] );
        }
        else
        {
            printf( "%.16g", m[ i ][ n - 1 ] );
        }
    }
    printf( "];\n" );
}

