//
// This file is released under the terms of the MIT License as detailed in the
// LICENSE.txt file which accompanies this software.
//

#define _USE_MATH_DEFINES
#include <cmath>

#include "../include/neuralfoil.h"
#include "matsolve.h"

#include <map>
#include <set>
#include <filesystem>

#include "npy/tensor.h"
#include "npy/npy.h"
#include "npy/npz.h"

namespace nf
{

// flipx as a signed permutation.  The upper and lower CST weights swap and change sign, CST_le and
// sin( 2 alpha ) change sign, and the upper and lower transition locations swap.
static signed_permutation make_flipx_permutation()
{
    const int n = 25;
    signed_permutation P;
    P.index.resize( n );
    P.sign.assign( n, 1.0 );
    for ( int i = 0; i < n; i++ )
    {
        P.index[ i ] = i;
    }

    // Flip Kulfan CST coefficients
    const int ncst = 8;
    for ( int i = 0; i < ncst; i++ )
    {
        P.index[ i ] = i + ncst;
        P.sign[ i ] = -1.0;
        P.index[ i + ncst ] = i;
        P.sign[ i + ncst ] = -1.0;
    }

    P.sign[ 16 ] = -1.0;  // CST_le
    P.sign[ 18 ] = -1.0;  // sin ( 2.0 * alpharad )

    P.index[ 23 ] = 24;  // xtr_upper / xtr_lower
    P.index[ 24 ] = 23;  // xtr_lower / xtr_upper

    return P;
}

static const signed_permutation & flipx_permutation()
{
    static const signed_permutation P = make_flipx_permutation();
    return P;
}

// unflipy as a signed permutation.  CL and CM change sign, and each upper and lower pair of outputs swaps, ue
// with a change of sign.
static signed_permutation make_unflipy_permutation()
{
    constexpr int isurf = 6; // Index for start of surface data.
    constexpr int nsurf = 32; // Number of surface data points.
    const int n = isurf + nsurf * 6;

    signed_permutation P;
    P.index.resize( n );
    P.sign.assign( n, 1.0 );
    for ( int i = 0; i < n; i++ )
    {
        P.index[ i ] = i;
    }

    P.sign[ 1 ] = -1.0;  // CL
    P.sign[ 3 ] = -1.0;  // CM
    P.index[ 4 ] = 5;  // switch Top_Xtr with Bot_Xtr
    P.index[ 5 ] = 4;  // switch Bot_Xtr with Top_Xtr

    for ( int i = 0; i < nsurf; i++ )
    {
        int j = i + isurf;

        // switch upper and lower Ret, H
        P.index[ j ] = j + nsurf * 3;
        P.index[ j + nsurf ] = j + nsurf * 4;

        P.index[ j + nsurf * 3 ] = j;
        P.index[ j + nsurf * 4 ] = j + nsurf;

        // switch upper_bl_ue/vinf with lower_bl_ue/vinf
        P.index[ j + nsurf * 2 ] = j + nsurf * 5;
        P.sign[ j + nsurf * 2 ] = -1.0;
        P.index[ j + nsurf * 5 ] = j + nsurf * 2;
        P.sign[ j + nsurf * 5 ] = -1.0;
    }

    return P;
}

static const signed_permutation & unflipy_permutation()
{
    static const signed_permutation P = make_unflipy_permutation();
    return P;
}

neuralfoil::neuralfoil()
{
    m_LoadSuccess = false;
}

bool neuralfoil::load( const std::string & datafile, const std::string & scalefile )
{
    // Assume success, set to false for any detected problem.
    m_LoadSuccess = true;

    if ( std::filesystem::exists( scalefile ) )
    {
        try
        {
            npy::inpzstream input( scalefile );

            const npy::tensor < float > & mean_inputs_scaled = input.read < float >( "mean_inputs_scaled.npy" );

            std::vector < size_t > shape = mean_inputs_scaled.shape();

            if ( shape.size() == 1 )
            {
                const int n = shape[ 0 ];
                m_InputScale.resize( n );

                for ( int i = 0; i < n; ++i )
                {
                    m_InputScale[ i ] = mean_inputs_scaled( i );
                }
            }
            else
            {
                m_LoadSuccess = false;
            }


            const npy::tensor < double > & inv_cov_inputs_scaled = input.read < double >( "inv_cov_inputs_scaled.npy" );

            shape = inv_cov_inputs_scaled.shape();
            int rows = static_cast < int >( shape[ 0 ] );
            int cols = static_cast < int >( shape[ 1 ] );

            m_InputCovScale.resize( rows, std::vector < double > ( cols, 0.0 ) );

            for ( int i = 0; i < rows; ++i )
            {
                for ( int k = 0; k < cols; ++k )
                {
                    m_InputCovScale[ i ][ k ] = inv_cov_inputs_scaled( i, k );
                }
            }

        }
        catch ( const std::exception & e )
        {
            printf( "neuralfoil::load() error reading %s.\n%s\n", scalefile.c_str(), e.what() );
            m_LoadSuccess = false;
        }
    }
    else
    {
        printf( "neuralfoil::load() %s not found.\n", scalefile.c_str() );
        m_LoadSuccess = false;
    }

    if ( std::filesystem::exists( datafile ) )
    {
        try
        {
            npy::inpzstream input( datafile );

            std::vector < std::string > keys = input.keys();

            std::map < std::string, npy::tensor < float >  > tensors;

            std::set < int > layer_indices;

            for( size_t i = 0; i < keys.size(); i++ )
            {
                std::string key = keys[ i ];
                size_t firstDot = key.find( '.' );
                size_t secondDot = key.find( '.', firstDot + 1 );
                std::string numberStr = key.substr( firstDot + 1, secondDot - ( firstDot + 1 ) );
                layer_indices.insert( std::stoi( numberStr ) );

                tensors.emplace( keys[i], input.read < float >( keys[i] ) );
            }

            std::vector < int > layer_indx_vec;
            layer_indx_vec.reserve( layer_indices.size() );
            for ( auto it = layer_indices.begin(); it != layer_indices.end(); it++ )
            {
                layer_indx_vec.push_back( *it );
            }


            m_Weights.resize( layer_indx_vec.size() );
            m_Biases.resize( layer_indx_vec.size() );
            for ( size_t ilayer = 0; ilayer < layer_indx_vec.size(); ilayer++ )
            {
                std::string wkey = "net." + std::to_string( layer_indx_vec[ilayer] ) + ".weight.npy";
                const npy::tensor < float > &w = tensors.at( wkey );
                std::string bkey = "net." + std::to_string( layer_indx_vec[ilayer] ) + ".bias.npy";
                const npy::tensor < float > &b = tensors.at( bkey );


                std::vector < size_t > wshape = w.shape();
                int rows = static_cast < int >( wshape[ 0 ] );
                int cols = static_cast < int >( wshape[ 1 ] );

                m_Weights[ ilayer ].resize( rows, std::vector < double > ( cols, 0.0 ) );

                for ( int i = 0; i < rows; ++i )
                {
                    for ( int k = 0; k < cols; ++k )
                    {
                        m_Weights[ ilayer ][ i ][ k ] = w( i, k );
                    }
                }

                std::vector < size_t > bshape = b.shape();
                size_t brows = bshape[ 0 ];
                m_Biases[ ilayer ].resize( brows, 0.0 );

                for ( int i = 0; i < brows; ++i )
                {
                    m_Biases[ ilayer ][ i ] = b( i );
                }
            }
        }
        catch ( std::exception & e )
        {
            printf( "neuralfoil::load() error reading %s.\n%s\n", datafile.c_str(), e.what() );
            m_LoadSuccess = false;
        }
    }
    else
    {
        printf( "neuralfoil::load() %s not found.\n", datafile.c_str() );
        m_LoadSuccess = false;
    }

    return m_LoadSuccess;
}

void neuralfoil::evaluate( double & analysis_confidence,
               double & CL,
               double & CD,
               double & CM,
               double & Top_Xtr,
               double & Bot_Xtr,
               std::vector < double > & upper_bl_ue_over_vinf,
               std::vector < double > & lower_bl_ue_over_vinf,
               std::vector < double > & upper_theta,
               std::vector < double > & lower_theta,
               std::vector < double > & upper_H,
               std::vector < double > & lower_H,
               const std::vector < double > & CST_up,
               const std::vector < double > & CST_low,
               const double & CST_le,
               const double & CST_te,
               const double & alpharad,
               const double & Re,
               const double & n_crit,
               const double & xtr_upper,
               const double & xtr_lower ) const
{
    if ( !m_LoadSuccess )
    {
        printf( "NeuralFoil model not loaded.\n" );
        return;
    }

    std::vector < double > x;

    inputs( x, CST_up, CST_low, CST_le,
            CST_te, alpharad,
            Re, n_crit, xtr_upper,
            xtr_lower );

    std::vector < double > y;
    evaluate( x, y );

    unpacky( y, Re,
           analysis_confidence,
           CL,
           CD,
           CM,
           Top_Xtr,
           Bot_Xtr,
           upper_bl_ue_over_vinf,
           lower_bl_ue_over_vinf,
           upper_theta,
           lower_theta,
           upper_H,
           lower_H );
}

void neuralfoil::evaluate_with_derivatives( double & analysis_confidence,
                                            double & CL,
                                            double & CD,
                                            double & CM,
                                            double & Top_Xtr,
                                            double & Bot_Xtr,
                                            std::vector < double > & upper_bl_ue_over_vinf,
                                            std::vector < double > & lower_bl_ue_over_vinf,
                                            std::vector < double > & upper_theta,
                                            std::vector < double > & lower_theta,
                                            std::vector < double > & upper_H,
                                            std::vector < double > & lower_H,
                                            std::vector < std::vector < double > > & jacobian,
                                            const std::vector < double > & CST_up,
                                            const std::vector < double > & CST_low,
                                            const double & CST_le,
                                            const double & CST_te,
                                            const double & alpharad,
                                            const double & Re,
                                            const double & n_crit,
                                            const double & xtr_upper,
                                            const double & xtr_lower ) const
{
    if ( !m_LoadSuccess )
    {
        printf( "NeuralFoil model not loaded.\n" );
        return;
    }

    std::vector < double > x_net;
    inputs( x_net, CST_up, CST_low, CST_le, CST_te, alpharad, Re, n_crit, xtr_upper, xtr_lower );

    // Forward mode, one tangent per input through all rows of the last layer.
    std::vector < std::vector < double > > xdot( NUM_INPUTS );
    for ( int k = 0; k < NUM_INPUTS; k++ )
    {
        input_tangent( xdot[ k ], k, alpharad, Re );
    }

    const int nout = static_cast < int >( m_Biases.back().size() );
    std::vector < double > y_net;
    std::vector < std::vector < double > > ydot;
    evaluate_with_tangents( x_net, xdot, nout, y_net, ydot );

    unpacky( y_net, Re,
             analysis_confidence, CL, CD, CM, Top_Xtr, Bot_Xtr,
             upper_bl_ue_over_vinf, lower_bl_ue_over_vinf,
             upper_theta, lower_theta, upper_H, lower_H );

    std::vector < std::vector < double > > dyf_dy;
    std::vector < double > dyf_dRe;
    unpacky_derivatives( dyf_dy, dyf_dRe, y_net, Re );

    // jacobian = dyf_dy * ydot, over the one or two nonzero entries in each row of dyf_dy.
    jacobian.assign( dyf_dy.size(), std::vector < double > ( NUM_INPUTS, 0.0 ) );
    for ( size_t i = 0; i < dyf_dy.size(); i++ )
    {
        for ( size_t j = 0; j < dyf_dy[ i ].size(); j++ )
        {
            if ( dyf_dy[ i ][ j ] != 0.0 )
            {
                for ( int k = 0; k < NUM_INPUTS; k++ )
                {
                    jacobian[ i ][ k ] += dyf_dy[ i ][ j ] * ydot[ j ][ k ];
                }
            }
        }
    }

    // unpacky also depends on Re directly.
    for ( size_t i = 0; i < jacobian.size(); i++ )
    {
        jacobian[ i ][ 19 ] += dyf_dRe[ i ];
    }
}

void neuralfoil::evaluate( double & analysis_confidence,
               double & CL,
               double & CD,
               double & CM,
               double & Top_Xtr,
               double & Bot_Xtr,
               const std::vector < double > & CST_up,
               const std::vector < double > & CST_low,
               const double & CST_le,
               const double & CST_te,
               const double & alpharad,
               const double & Re,
               const double & n_crit,
               const double & xtr_upper,
               const double & xtr_lower ) const
{
    if ( !m_LoadSuccess )
    {
        printf( "NeuralFoil model not loaded.\n" );
        return;
    }

    std::vector < double > x;

    inputs( x, CST_up, CST_low, CST_le,
            CST_te, alpharad,
            Re, n_crit, xtr_upper,
            xtr_lower );

    // Only the scalar rows of the last layer, with no tangents.
    std::vector < double > y;
    std::vector < std::vector < double > > ydot;
    evaluate_with_tangents( x, std::vector < std::vector < double > > (), NUM_SCALAR_OUTPUTS, y, ydot );

    unpacky( y,
           analysis_confidence,
           CL,
           CD,
           CM,
           Top_Xtr,
           Bot_Xtr );
}

void neuralfoil::evaluate_with_derivatives( double & analysis_confidence,
                                            double & CL,
                                            double & CD,
                                            double & CM,
                                            double & Top_Xtr,
                                            double & Bot_Xtr,
                                            std::vector < std::vector < double > > & jacobian,
                                            const std::vector < double > & CST_up,
                                            const std::vector < double > & CST_low,
                                            const double & CST_le,
                                            const double & CST_te,
                                            const double & alpharad,
                                            const double & Re,
                                            const double & n_crit,
                                            const double & xtr_upper,
                                            const double & xtr_lower ) const
{
    if ( !m_LoadSuccess )
    {
        printf( "NeuralFoil model not loaded.\n" );
        return;
    }

    // Reverse mode, one adjoint per output, costs less than forward mode with one tangent per input.
    std::vector < int > of( NUM_SCALAR_OUTPUTS );
    for ( int i = 0; i < NUM_SCALAR_OUTPUTS; i++ )
    {
        of[ i ] = i;
    }

    evaluate_with_derivatives_of( analysis_confidence, CL, CD, CM, Top_Xtr, Bot_Xtr, jacobian, of,
                                  CST_up, CST_low, CST_le, CST_te, alpharad, Re, n_crit, xtr_upper, xtr_lower );
}

void neuralfoil::evaluate_with_derivatives_wrt( double & analysis_confidence,
                                                double & CL,
                                                double & CD,
                                                double & CM,
                                                double & Top_Xtr,
                                                double & Bot_Xtr,
                                                std::vector < std::vector < double > > & jacobian,
                                                const std::vector < int > & wrt,
                                                const std::vector < double > & CST_up,
                                                const std::vector < double > & CST_low,
                                                const double & CST_le,
                                                const double & CST_te,
                                                const double & alpharad,
                                                const double & Re,
                                                const double & n_crit,
                                                const double & xtr_upper,
                                                const double & xtr_lower ) const
{
    if ( !m_LoadSuccess )
    {
        printf( "NeuralFoil model not loaded.\n" );
        return;
    }

    std::vector < double > x_net;
    inputs( x_net, CST_up, CST_low, CST_le, CST_te, alpharad, Re, n_crit, xtr_upper, xtr_lower );

    // One network input tangent per listed input.
    const int nt = static_cast < int >( wrt.size() );
    std::vector < std::vector < double > > xdot( nt );
    for ( int t = 0; t < nt; t++ )
    {
        input_tangent( xdot[ t ], wrt[ t ], alpharad, Re );
    }

    std::vector < double > y_net;
    std::vector < std::vector < double > > ydot;
    evaluate_with_tangents( x_net, xdot, NUM_SCALAR_OUTPUTS, y_net, ydot );

    unpacky( y_net, analysis_confidence, CL, CD, CM, Top_Xtr, Bot_Xtr );

    // Each scalar output depends only on its own network output.
    std::vector < std::vector < double > > dyf_dy;
    unpacky_derivatives( dyf_dy, y_net );

    jacobian.assign( NUM_SCALAR_OUTPUTS, std::vector < double > ( nt, 0.0 ) );
    for ( int i = 0; i < NUM_SCALAR_OUTPUTS; i++ )
    {
        for ( int t = 0; t < nt; t++ )
        {
            jacobian[ i ][ t ] = dyf_dy[ i ][ i ] * ydot[ i ][ t ];
        }
    }
}

void neuralfoil::evaluate_with_derivatives_of( double & analysis_confidence,
                                               double & CL,
                                               double & CD,
                                               double & CM,
                                               double & Top_Xtr,
                                               double & Bot_Xtr,
                                               std::vector < std::vector < double > > & jacobian,
                                               const std::vector < int > & of,
                                               const std::vector < double > & CST_up,
                                               const std::vector < double > & CST_low,
                                               const double & CST_le,
                                               const double & CST_te,
                                               const double & alpharad,
                                               const double & Re,
                                               const double & n_crit,
                                               const double & xtr_upper,
                                               const double & xtr_lower ) const
{
    if ( !m_LoadSuccess )
    {
        printf( "NeuralFoil model not loaded.\n" );
        return;
    }

    std::vector < double > x_net;
    inputs( x_net, CST_up, CST_low, CST_le, CST_te, alpharad, Re, n_crit, xtr_upper, xtr_lower );

    // One adjoint seed per listed output, on its network output.
    const int ns = static_cast < int >( of.size() );
    std::vector < std::vector < double > > ybar( ns, std::vector < double > ( NUM_SCALAR_OUTPUTS, 0.0 ) );
    for ( int s = 0; s < ns; s++ )
    {
        if ( of[ s ] >= 0 && of[ s ] < NUM_SCALAR_OUTPUTS )
        {
            ybar[ s ][ of[ s ] ] = 1.0;
        }
    }

    std::vector < double > y_net;
    std::vector < std::vector < double > > xbar;
    evaluate_with_adjoints( x_net, ybar, y_net, xbar );

    unpacky( y_net, analysis_confidence, CL, CD, CM, Top_Xtr, Bot_Xtr );

    std::vector < std::vector < double > > dyf_dy;
    unpacky_derivatives( dyf_dy, y_net );

    // Chain the network input adjoints to the inputs, one input column at a time.
    jacobian.assign( ns, std::vector < double > ( NUM_INPUTS, 0.0 ) );
    std::vector < double > dx;
    for ( int k = 0; k < NUM_INPUTS; k++ )
    {
        input_tangent( dx, k, alpharad, Re );
        for ( int s = 0; s < ns; s++ )
        {
            if ( of[ s ] >= 0 && of[ s ] < NUM_SCALAR_OUTPUTS )
            {
                double sum = 0.0;
                for ( size_t j = 0; j < dx.size(); j++ )
                {
                    sum += xbar[ s ][ j ] * dx[ j ];
                }
                jacobian[ s ][ k ] = dyf_dy[ of[ s ] ][ of[ s ] ] * sum;
            }
        }
    }
}

double neuralfoil::sigmoid( const double x )
{
    return 1.0 / ( 1.0 + std::exp( -x ) );
}

double neuralfoil::sigmoid_with_derivative( double x, double & dsigmoid_dx )
{
    double s = sigmoid( x );
    dsigmoid_dx = s * ( 1.0 - s );
    return s;
}

double neuralfoil::swish( const double x, const double beta )
{
    return x * sigmoid( beta * x );
}

double neuralfoil::swish_with_derivative( double x, double & dsw_dx, double beta )
{
    double s = sigmoid( beta * x );
    double sw = s * x;
    // swish'(x) = beta * swish(x) + sigmoid(beta * x) * (1 - beta * swish(x))
    dsw_dx = beta * sw + s * ( 1.0 - beta * sw );
    return sw;
}

double neuralfoil::squared_mahalanobis_distance( const std::vector < double > & x ) const
{
    const size_t N_inputs = x.size();

    std::vector < double > diff( N_inputs );
    for ( size_t j = 0; j < N_inputs; ++j )
    {
        diff[ j ] = x[ j ] - m_InputScale[ j ];
    }

    std::vector < double > temp;
    multiply( m_InputCovScale, diff, temp );

    double dist = 0.0;
    for ( size_t j = 0; j < N_inputs; ++j )
    {
        dist += diff[ j ] * temp[ j ];
    }

    return dist;
}

void neuralfoil::mahalanobis_distance_derivatives( std::vector < double > & ddist_dx,
                                                   const std::vector < double > & x ) const
{
    const size_t n = x.size();
    std::vector < double > diff( n );
    for ( size_t j = 0; j < n; ++j )
    {
        diff[ j ] = x[ j ] - m_InputScale[ j ];
    }

    // Distance is (x-mu)^T * S^-1 * (x-mu).
    // Since S^-1 is symmetric (covariance inverse), the derivative is 2 * S^-1 * (x-mu).
    std::vector < double > tmp;
    multiply( m_InputCovScale, diff, tmp );

    ddist_dx.resize( n );
    for ( size_t j = 0; j < n; ++j )
    {
        ddist_dx[ j ] = 2.0 * tmp[ j ];
    }
}

// This was baked into training in order to ensure the network asymptotes to zero analysis confidence far away from the
// training data.  Each symmetry path subtracts it from its confidence output, y0.
void neuralfoil::subtract_confidence_asymptote( double & y0, const std::vector < double > & x ) const
{
    const int N_Input = 25;
    y0 = y0 - squared_mahalanobis_distance( x ) / ( 2.0 * N_Input );
}

// Adds the derivatives of subtract_confidence_asymptote to dy0_dx, the derivatives of y0 with respect to x.
void neuralfoil::add_confidence_asymptote_derivatives( std::vector < double > & dy0_dx, const std::vector < double > & x ) const
{
    const int N_Input = 25;
    std::vector < double > ddist_dx;
    mahalanobis_distance_derivatives( ddist_dx, x );
    plus_equals( dy0_dx, ddist_dx, -1.0 / ( 2.0 * N_Input ) );
}

void neuralfoil::net( std::vector < double > x, std::vector < double > & y ) const
{

    for ( int ilayer = 0; ilayer < m_Biases.size(); ilayer++ )
    {
        multiply( m_Weights[ ilayer ], x, y );

        for ( int i = 0; i < y.size(); i++ )
        {
            y[ i ] += m_Biases[ ilayer ][ i ];
        }

        if ( ilayer < m_Biases.size() - 1 )
        {
            x.resize( y.size() );
            for ( size_t i = 0; i < y.size(); i++ )
            {
                x[ i ] = swish( y[ i ] );
            }
        }
    }

}

void neuralfoil::net_with_derivatives( std::vector < double > x,
                                       std::vector < double > & y,
                                       std::vector < std::vector < double > > & dy_dx ) const
{

    for ( int ilayer = 0; ilayer < m_Weights.size(); ilayer++ )
    {
        multiply( m_Weights[ ilayer ], x, y );

        for ( int i = 0; i < y.size(); i++ )
        {
            y[ i ] += m_Biases[ ilayer ][ i ];
        }

        std::vector < std::vector < double > > dlayer_dprev = m_Weights[ ilayer ];

        if ( ilayer < m_Weights.size() - 1 )
        {
            x.resize( y.size() );
            for ( size_t i = 0; i < y.size(); i++ )
            {
                double dsw_dx;
                x[ i ] = swish_with_derivative( y[ i ], dsw_dx );
                for ( size_t j = 0; j < dlayer_dprev[ i ].size(); j++ )
                {
                    dlayer_dprev[ i ][ j ] *= dsw_dx;
                }
            }
        }

        if ( ilayer == 0 )
        {
            dy_dx = dlayer_dprev;
        }
        else
        {
            std::vector < std::vector < double > > next_J;
            multiply( dlayer_dprev, dy_dx, next_J );
            dy_dx = next_J;
        }
    }
}

void neuralfoil::evaluate( const std::vector < double > & x, std::vector < double > & y ) const
{
    // All rows of the last layer, with no tangents.
    const int nout = static_cast < int >( m_Biases.back().size() );
    std::vector < std::vector < double > > ydot;
    evaluate_with_tangents( x, std::vector < std::vector < double > > (), nout, y, ydot );
}

void neuralfoil::evaluate_with_derivatives( const std::vector < double > & x,
                                            std::vector < double > & y_fused,
                                            std::vector < std::vector < double > > & dyfused_dx ) const
{
    // forward pass with symmetry logic and its derivatives
    std::vector < double > y_normal, xflip, yflip, yunflip;
    std::vector < std::vector < double > > dy_dx, dyflip_dxflip;

    // Normal path
    net_with_derivatives( x, y_normal, dy_dx );

    // confidence asymptote derivative for normal path
    subtract_confidence_asymptote( y_normal[ 0 ], x );
    add_confidence_asymptote_derivatives( dy_dx[ 0 ], x );

    // Flip path
    flipx( x, xflip );
    net_with_derivatives( xflip, yflip, dyflip_dxflip );

    subtract_confidence_asymptote( yflip[ 0 ], xflip );
    add_confidence_asymptote_derivatives( dyflip_dxflip[ 0 ], xflip );

    // Calculate y_fused and dy_fused / dx
    unflipy( yflip, yunflip );
    fusey( y_normal, yunflip, y_fused );

    // Derivatives of symmetry steps.  flipx and unflipy are signed permutations and fusey is diagonal, so each
    // applies directly.  flipx is its own transpose, so a row of dyflip/dxflip times dxflip/dx is its flip.
    // dyunflip/dx is the unflip of each column of dyflip/dx.
    const size_t n_out = y_normal.size();
    const size_t n_in = x.size();

    std::vector < std::vector < double > > dyflip_dx;
    std::vector < std::vector < double > > dyunflip_dx;
    permute_rows( flipx_permutation(), dyflip_dxflip, dyflip_dx );
    permute_columns( unflipy_permutation(), dyflip_dx, dyunflip_dx );

    std::vector < double > dfuse;
    fusey_derivatives( dfuse, y_normal, yunflip );

    // Chain rule: dyfused/dx = dfuse * ( dy/dx + dyunflip/dx )
    dyfused_dx.assign( n_out, std::vector < double > ( n_in, 0.0 ) );
    for ( size_t i = 0; i < n_out; i++ )
    {
        for ( size_t k = 0; k < n_in; k++ )
        {
            const double term1 = dfuse[ i ] * dy_dx[ i ][ k ];
            const double term2 = dfuse[ i ] * dyunflip_dx[ i ][ k ];
            dyfused_dx[ i ][ k ] = term1 + term2;
        }
    }
}

// Both symmetry paths through the network at once, each a value column followed by mp - 1 tangent columns.
// X holds the 25 network inputs of each of the m columns, X[ c * 25 + j ].  Column c is a value when
// c % mp == 0, otherwise a tangent of the value before it.  Y returns the first nlast rows of the last layer,
// Y[ c * nlast + i ].  When Z is not null, it returns the pre-activation of each hidden layer,
// Z[ l ][ c * n + i ].
void neuralfoil::net_columns( const std::vector < double > & X,
                              const int m,
                              const int mp,
                              const int nlast,
                              std::vector < double > & Y,
                              std::vector < std::vector < double > > * Z ) const
{
    const int nlayer = static_cast < int >( m_Weights.size() );
    const int N_Input = 25;

    // A tangent of the network inputs has only a few nonzero entries; alpha has three, Re one.
    std::vector < std::vector < int > > nonzero( m );
    for ( int c = 0; c < m; c++ )
    {
        if ( c % mp != 0 )
        {
            for ( int j = 0; j < N_Input; j++ )
            {
                if ( X[ c * N_Input + j ] != 0.0 )
                {
                    nonzero[ c ].push_back( j );
                }
            }
        }
    }

    std::vector < double > A;
    std::vector < double > Zl;

    for ( int ilayer = 0; ilayer < nlayer; ilayer++ )
    {
        const std::vector < std::vector < double > > & W = m_Weights[ ilayer ];
        const std::vector < double > & b = m_Biases[ ilayer ];
        const bool last = ( ilayer == nlayer - 1 );

        int nrows = static_cast < int >( W.size() );
        if ( last && nrows > nlast )
        {
            nrows = nlast;
        }

        Zl.assign( nrows * m, 0.0 );

        if ( ilayer == 0 )
        {
            // Value columns are dense, tangent columns sparse.
            for ( int c = 0; c < m; c++ )
            {
                const double * x = X.data() + c * N_Input;
                for ( int i = 0; i < nrows; i++ )
                {
                    const std::vector < double > & w = W[ i ];
                    double sum = 0.0;
                    if ( c % mp == 0 )
                    {
                        for ( int j = 0; j < N_Input; j++ )
                        {
                            sum += w[ j ] * x[ j ];
                        }
                    }
                    else
                    {
                        for ( size_t k = 0; k < nonzero[ c ].size(); k++ )
                        {
                            const int j = nonzero[ c ][ k ];
                            sum += w[ j ] * x[ j ];
                        }
                    }
                    Zl[ c * nrows + i ] = sum;
                }
            }
        }
        else
        {
            multiply_columns( W, nrows, A.data(), m, Zl.data() );
        }

        for ( int c = 0; c < m; c += mp )
        {
            for ( int i = 0; i < nrows; i++ )
            {
                Zl[ c * nrows + i ] += b[ i ];
            }
        }

        if ( last )
        {
            Y = Zl;
        }
        else
        {
            if ( Z )
            {
                Z->push_back( Zl );
            }

            // swish on the values, its derivative on the tangents.
            A.resize( nrows * m );
            for ( int c = 0; c < m; c += mp )
            {
                for ( int i = 0; i < nrows; i++ )
                {
                    double dsw_dx;
                    A[ c * nrows + i ] = swish_with_derivative( Zl[ c * nrows + i ], dsw_dx );
                    for ( int t = 1; t < mp; t++ )
                    {
                        A[ ( c + t ) * nrows + i ] = dsw_dx * Zl[ ( c + t ) * nrows + i ];
                    }
                }
            }
        }
    }
}

// The first nout fused network outputs and their tangents along each column of xdot.  This is evaluate( x, y )
// and the matching rows of evaluate_with_derivatives( x, y, dy_dx ) * xdot, without forming dy_dx.
void neuralfoil::evaluate_with_tangents( const std::vector < double > & x,
                                         const std::vector < std::vector < double > > & xdot,
                                         const int nout,
                                         std::vector < double > & y,
                                         std::vector < std::vector < double > > & ydot ) const
{
    const int N_Input = 25;
    const int nt = static_cast < int >( xdot.size() );
    const int mp = 1 + nt;
    const int m = 2 * mp;

    // Path 0 is x and its tangents, path 1 their flip.  flipx is linear, so it flips the tangents too.
    std::vector < double > X( N_Input * m );
    for ( int j = 0; j < N_Input; j++ )
    {
        X[ j ] = x[ j ];
    }
    for ( int t = 0; t < nt; t++ )
    {
        for ( int j = 0; j < N_Input; j++ )
        {
            X[ ( 1 + t ) * N_Input + j ] = xdot[ t ][ j ];
        }
    }
    permute_columns( flipx_permutation(), X.data(), N_Input, mp, X.data() + mp * N_Input );

    std::vector < double > Y;
    net_columns( X, m, mp, nout, Y, nullptr );

    // The confidence asymptote of each path, on its value and its tangents.
    std::vector < double > xpath( N_Input );
    std::vector < double > dy0_dx;
    for ( int p = 0; p < 2; p++ )
    {
        const int c = p * mp;
        xpath.assign( X.begin() + c * N_Input, X.begin() + ( c + 1 ) * N_Input );
        subtract_confidence_asymptote( Y[ c * nout ], xpath );

        dy0_dx.assign( N_Input, 0.0 );
        add_confidence_asymptote_derivatives( dy0_dx, xpath );
        for ( int t = 1; t < mp; t++ )
        {
            for ( int j = 0; j < N_Input; j++ )
            {
                Y[ ( c + t ) * nout ] += dy0_dx[ j ] * X[ ( c + t ) * N_Input + j ];
            }
        }
    }

    // unflipy is linear, so it unflips the tangents too.
    std::vector < double > Yunflip( nout * mp );
    permute_columns( unflipy_permutation(), Y.data() + mp * nout, nout, mp, Yunflip.data() );

    const std::vector < double > ynormal( Y.begin(), Y.begin() + nout );
    const std::vector < double > yunflip( Yunflip.begin(), Yunflip.begin() + nout );
    fusey( ynormal, yunflip, y );

    std::vector < double > dfuse;
    fusey_derivatives( dfuse, ynormal, yunflip );

    ydot.assign( nout, std::vector < double > ( nt, 0.0 ) );
    for ( int i = 0; i < nout; i++ )
    {
        for ( int t = 0; t < nt; t++ )
        {
            ydot[ i ][ t ] = dfuse[ i ] * ( Y[ ( 1 + t ) * nout + i ] + Yunflip[ ( 1 + t ) * nout + i ] );
        }
    }
}

// The 6 fused scalar network outputs and, for each row of ybar, ybar * dy/dx.  This is evaluate( x, y ) and
// ybar * evaluate_with_derivatives( x, y, dy_dx ), without forming dy_dx.
void neuralfoil::evaluate_with_adjoints( const std::vector < double > & x,
                                         const std::vector < std::vector < double > > & ybar,
                                         std::vector < double > & y,
                                         std::vector < std::vector < double > > & xbar ) const
{
    const int N_Input = 25;
    const int nout = NUM_SCALAR_OUTPUTS;
    const int ns = static_cast < int >( ybar.size() );
    const int nlayer = static_cast < int >( m_Weights.size() );

    // Value pass of both paths, keeping each hidden layer's pre-activation.
    std::vector < double > X( N_Input * 2 );
    for ( int j = 0; j < N_Input; j++ )
    {
        X[ j ] = x[ j ];
    }
    permute_columns( flipx_permutation(), X.data(), N_Input, 1, X.data() + N_Input );
    const std::vector < double > xflip( X.begin() + N_Input, X.end() );

    std::vector < double > Y;
    std::vector < std::vector < double > > Z;
    net_columns( X, 2, 1, nout, Y, &Z );

    std::vector < double > ynormal( Y.begin(), Y.begin() + nout );
    std::vector < double > yflip( Y.begin() + nout, Y.begin() + 2 * nout );

    subtract_confidence_asymptote( ynormal[ 0 ], x );
    subtract_confidence_asymptote( yflip[ 0 ], xflip );

    std::vector < double > yunflip;
    unflipy( yflip, yunflip );
    fusey( ynormal, yunflip, y );

    std::vector < double > dfuse;
    fusey_derivatives( dfuse, ynormal, yunflip );

    // Seed the scalar rows of the last layer.  Column p * ns + s carries seed s back along path p.  unflipy is its
    // own transpose, so it carries a seed back through the unflip.
    const int mb = 2 * ns;
    std::vector < double > G( nout * mb, 0.0 );
    for ( int s = 0; s < ns; s++ )
    {
        for ( int i = 0; i < nout; i++ )
        {
            G[ s * nout + i ] = ybar[ s ][ i ] * dfuse[ i ];
        }
    }
    permute_columns( unflipy_permutation(), G.data(), nout, ns, G.data() + ns * nout );

    // Back through the layers.
    std::vector < double > Gin;
    for ( int ilayer = nlayer - 1; ilayer >= 0; ilayer-- )
    {
        const std::vector < std::vector < double > > & W = m_Weights[ ilayer ];

        int nrows = static_cast < int >( W.size() );
        if ( ilayer == nlayer - 1 && nrows > nout )
        {
            nrows = nout;
        }
        const int ncols = static_cast < int >( W[ 0 ].size() );

        Gin.assign( ncols * mb, 0.0 );
        multiply_transpose_columns( W, nrows, G.data(), mb, Gin.data() );

        if ( ilayer > 0 )
        {
            // Through the swish of the layer below.
            const std::vector < double > & Zl = Z[ ilayer - 1 ];
            for ( int p = 0; p < 2; p++ )
            {
                for ( int j = 0; j < ncols; j++ )
                {
                    double dsw_dx;
                    swish_with_derivative( Zl[ p * ncols + j ], dsw_dx );
                    for ( int s = 0; s < ns; s++ )
                    {
                        Gin[ ( p * ns + s ) * ncols + j ] *= dsw_dx;
                    }
                }
            }
        }

        G.swap( Gin );
    }

    // G now holds the adjoint of each path's network inputs.  Add the confidence asymptote, then return path 1
    // through flipx, which is its own transpose.
    std::vector < double > dy0_dx( N_Input, 0.0 );
    std::vector < double > dy0_dxflip( N_Input, 0.0 );
    add_confidence_asymptote_derivatives( dy0_dx, x );
    add_confidence_asymptote_derivatives( dy0_dxflip, xflip );

    for ( int s = 0; s < ns; s++ )
    {
        const double b0 = ybar[ s ][ 0 ] * dfuse[ 0 ];
        for ( int j = 0; j < N_Input; j++ )
        {
            G[ s * N_Input + j ] += b0 * dy0_dx[ j ];
            G[ ( ns + s ) * N_Input + j ] += b0 * dy0_dxflip[ j ];
        }
    }

    std::vector < double > Gflip( N_Input * ns );
    permute_columns( flipx_permutation(), G.data() + ns * N_Input, N_Input, ns, Gflip.data() );

    xbar.assign( ns, std::vector < double > ( N_Input, 0.0 ) );
    for ( int s = 0; s < ns; s++ )
    {
        for ( int j = 0; j < N_Input; j++ )
        {
            xbar[ s ][ j ] = G[ s * N_Input + j ] + Gflip[ s * N_Input + j ];
        }
    }
}

void neuralfoil::inputs( std::vector < double > & x,
                         const std::vector < double > & CST_up,
                         const std::vector < double > & CST_low,
                         const double & CST_le,
                         const double & CST_te,
                         const double & alpharad,
                         const double & Re,
                         const double & n_crit,
                         const double & xtr_upper,
                         const double & xtr_lower )
{
    const double ca = cos ( alpharad );
    const std::vector < double > xother = { CST_le,
                                            CST_te * 50.0,
                                            sin( 2.0 * alpharad ),
                                            ca,
                                            1.0 - ca * ca,
                                            ( log( Re ) - 12.5 ) / 3.5,
                                            ( n_crit - 9.0 ) / 4.5,
                                            xtr_upper,
                                            xtr_lower };
    x = CST_up;
    x.insert( x.end(), CST_low.begin(), CST_low.end() );
    x.insert( x.end(), xother.begin(), xother.end() );
}

void neuralfoil::inputs_derivatives( std::vector < std::vector < double > > & dx_du,
                                     const double & alpharad,
                                     const double & Re )
{
    dx_du.assign( 25, std::vector < double > ( 23, 0.0 ) );

    std::vector < double > dx;
    for ( int k = 0; k < 23; ++k )
    {
        input_tangent( dx, k, alpharad, Re );
        for ( int i = 0; i < 25; ++i )
        {
            dx_du[ i ][ k ] = dx[ i ];
        }
    }
}

// Column k of dx_du:  the derivative of the 25 network inputs with respect to input k of 23.
void neuralfoil::input_tangent( std::vector < double > & dx,
                                const int k,
                                const double & alpharad,
                                const double & Re )
{
    dx.assign( 25, 0.0 );
    if ( k < 16 )
    {
        dx[ k ] = 1.0;                                           // CST_up, CST_low
    }
    else if ( k == 16 )
    {
        dx[ 16 ] = 1.0;                                          // CST_le
    }
    else if ( k == 17 )
    {
        dx[ 17 ] = 50.0;                                         // CST_te
    }
    else if ( k == 18 )
    {
        dx[ 18 ] = 2.0 * cos( 2.0 * alpharad );                  // sin( 2 * alpha )
        dx[ 19 ] = -sin( alpharad );                             // cos( alpha )
        dx[ 20 ] = 2.0 * sin( alpharad ) * cos( alpharad );      // 1 - cos^2( alpha )
    }
    else if ( k == 19 )
    {
        dx[ 21 ] = 1.0 / ( 3.5 * Re );                           // ( log( Re ) - 12.5 ) / 3.5
    }
    else if ( k == 20 )
    {
        dx[ 22 ] = 1.0 / 4.5;                                    // ( n_crit - 9.0 ) / 4.5
    }
    else if ( k == 21 )
    {
        dx[ 23 ] = 1.0;                                          // xtr_upper
    }
    else if ( k == 22 )
    {
        dx[ 24 ] = 1.0;                                          // xtr_lower
    }
}

void neuralfoil::flipx( const std::vector < double > & x, std::vector < double > & xflip )
{
    permute( flipx_permutation(), x, xflip );
}

// The scalar outputs alone, or all of them.
void neuralfoil::unflipy( const std::vector < double > & y, std::vector < double > & yflip )
{
    permute( unflipy_permutation(), y, yflip );
}

void neuralfoil::fusey( const std::vector < double > & y, const std::vector < double > & yflip, std::vector < double > & yfuse )
{
    yfuse.resize( y.size() );

    for ( int i = 0; i < y.size(); i++ )
    {
        yfuse[ i ] = 0.5 * ( y[ i ] + yflip[ i ] );
    }

    yfuse[ 0 ] = sigmoid( yfuse[ 0 ] );  // Analysis confidence, a binary variable
    yfuse[ 4 ] = std::clamp( yfuse[ 4 ], 0.0, 1.0 );  // Top_Xtr
    yfuse[ 5 ] = std::clamp( yfuse[ 5 ], 0.0, 1.0 );  // Bot_Xtr
}

// The diagonal of dyfuse/dy, the same as dyfuse/dyunflip.
void neuralfoil::fusey_derivatives( std::vector < double > & dfuse,
                                    const std::vector < double > & y,
                                    const std::vector < double > & yunflip )
{
    const size_t n = y.size();
    dfuse.assign( n, 0.5 );

    double dsig;
    sigmoid_with_derivative( 0.5 * ( y[ 0 ] + yunflip[ 0 ] ), dsig );
    dfuse[ 0 ] = 0.5 * dsig;

    for ( size_t i = 4; i <= 5; i++ )
    {
        const double fused = 0.5 * ( y[ i ] + yunflip[ i ] );
        if ( fused < 0.0 || fused > 1.0 )
        {
            dfuse[ i ] = 0.0;
        }
    }
}

void neuralfoil::unpacky( const std::vector < double > & y, const double Re,
                          double & analysis_confidence,
                          double & CL,
                          double & CD,
                          double & CM,
                          double & Top_Xtr,
                          double & Bot_Xtr,
                          std::vector < double > & upper_bl_ue_over_vinf,
                          std::vector < double > & lower_bl_ue_over_vinf,
                          std::vector < double > & upper_theta,
                          std::vector < double > & lower_theta,
                          std::vector < double > & upper_H,
                          std::vector < double > & lower_H )
{
    unpacky( y, analysis_confidence, CL, CD, CM, Top_Xtr, Bot_Xtr );

    constexpr int isurf = 6; // Index for start of surface data.
    constexpr int nsurf = 32; // Number of surface data points.

    upper_bl_ue_over_vinf.resize( nsurf );
    lower_bl_ue_over_vinf.resize( nsurf );
    upper_theta.resize( nsurf );
    lower_theta.resize( nsurf );
    upper_H.resize( nsurf );
    lower_H.resize( nsurf );

    for ( int i = 0; i < nsurf; i++ )
    {
        const int j = i + isurf;

        upper_bl_ue_over_vinf[ i ] = y[ j + nsurf * 2 ];
        lower_bl_ue_over_vinf[ i ] = y[ j + nsurf * 5 ];

        upper_theta[ i ] = ( pow( 10.0, y[ j ] ) - 0.1 ) / ( std::abs( upper_bl_ue_over_vinf[ i ] ) * Re );
        upper_H[ i ] = 2.6 * exp( y[ j + nsurf ] );

        lower_theta[ i ] = ( pow( 10.0, y[ j + nsurf * 3 ] ) - 0.1 ) / ( std::abs( lower_bl_ue_over_vinf[ i ] ) * Re );
        lower_H[ i ] = 2.6 * exp( y[ j + nsurf * 4 ] );
    }
}

void neuralfoil::unpacky( const std::vector < double > & y,
                          double & analysis_confidence,
                          double & CL,
                          double & CD,
                          double & CM,
                          double & Top_Xtr,
                          double & Bot_Xtr )
{
    analysis_confidence = y[ 0 ];
    CL = 0.5 * y[ 1 ];
    CD = exp( ( y[ 2 ] - 2.0 ) * 2.0 );
    CM = y[ 3 ] / 20.0;
    Top_Xtr = y[ 4 ];
    Bot_Xtr = y[ 5 ];
}

void neuralfoil::unpacky_derivatives( std::vector < std::vector < double > > & dyf_dy,
                                      const std::vector < double > & y_net )
{
    dyf_dy.assign( 6, std::vector < double > ( y_net.size(), 0.0 ) );
    dyf_dy[ 0 ][ 0 ] = 1.0;
    dyf_dy[ 1 ][ 1 ] = 0.5;
    double CD_val = exp( ( y_net[ 2 ] - 2.0 ) * 2.0 );
    dyf_dy[ 2 ][ 2 ] = 2.0 * CD_val;
    dyf_dy[ 3 ][ 3 ] = 1.0 / 20.0;
    dyf_dy[ 4 ][ 4 ] = 1.0;
    dyf_dy[ 5 ][ 5 ] = 1.0;
}

// dyf_dRe is the derivative with respect to the Re argument of unpacky, holding y_net fixed.
void neuralfoil::unpacky_derivatives( std::vector < std::vector < double > > & dyf_dy,
                                      std::vector < double > & dyf_dRe,
                                      const std::vector < double > & y_net,
                                      const double Re )
{
    const size_t n_out = y_net.size();
    // Number of scalar outputs (6) + detailed BL outputs (nsurf*6)
    constexpr int nsurf = 32;
    dyf_dy.assign( 6 + nsurf * 6, std::vector < double > ( n_out, 0.0 ) );
    dyf_dRe.assign( 6 + nsurf * 6, 0.0 );

    // Scalar outputs
    dyf_dy[ 0 ][ 0 ] = 1.0;
    dyf_dy[ 1 ][ 1 ] = 0.5;
    double CD = exp( ( y_net[ 2 ] - 2.0 ) * 2.0 );
    dyf_dy[ 2 ][ 2 ] = 2.0 * CD;
    dyf_dy[ 3 ][ 3 ] = 1.0 / 20.0;
    dyf_dy[ 4 ][ 4 ] = 1.0;
    dyf_dy[ 5 ][ 5 ] = 1.0;

    // Vector/Surface outputs
    constexpr int isurf = 6;
    for ( int i = 0; i < nsurf; i++ )
    {
        const int j = i + isurf;
        const int row_ue_u = 6 + i;
        const int row_ue_l = 6 + nsurf + i;
        const int row_theta_u = 6 + nsurf * 2 + i;
        const int row_theta_l = 6 + nsurf * 3 + i;
        const int row_H_u = 6 + nsurf * 4 + i;
        const int row_H_l = 6 + nsurf * 5 + i;

        // upper_bl_ue_over_vinf[i] = y[j + nsurf * 2]
        dyf_dy[ row_ue_u ][ j + nsurf * 2 ] = 1.0;
        // lower_bl_ue_over_vinf[i] = y[j + nsurf * 5]
        dyf_dy[ row_ue_l ][ j + nsurf * 5 ] = 1.0;

        double ue_u = y_net[ j + nsurf * 2 ];
        double ue_l = y_net[ j + nsurf * 5 ];

        // upper_theta[i] = (pow(10, y[j]) - 0.1) / (abs(ue_u) * Re)
        double term_u = pow( 10.0, y_net[ j ] );
        dyf_dy[ row_theta_u ][ j ] = ( log( 10.0 ) * term_u ) / ( std::abs( ue_u ) * Re );
        dyf_dy[ row_theta_u ][ j + nsurf * 2 ] = - ( term_u - 0.1 ) / ( ue_u * std::abs( ue_u ) * Re );
        dyf_dRe[ row_theta_u ] = - ( ( term_u - 0.1 ) / ( std::abs( ue_u ) * Re ) ) / Re;

        // lower_theta[i] = (pow(10, y[j + nsurf * 3]) - 0.1) / (abs(ue_l) * Re)
        double term_l = pow( 10.0, y_net[ j + nsurf * 3 ] );
        dyf_dy[ row_theta_l ][ j + nsurf * 3 ] = ( log( 10.0 ) * term_l ) / ( std::abs( ue_l ) * Re );
        dyf_dy[ row_theta_l ][ j + nsurf * 5 ] = - ( term_l - 0.1 ) / ( ue_l * std::abs( ue_l ) * Re );
        dyf_dRe[ row_theta_l ] = - ( ( term_l - 0.1 ) / ( std::abs( ue_l ) * Re ) ) / Re;

        // upper_H[i] = 2.6 * exp(y[j + nsurf])
        dyf_dy[ row_H_u ][ j + nsurf ] = 2.6 * exp( y_net[ j + nsurf ] );
        // lower_H[i] = 2.6 * exp(y[j + nsurf * 4])
        dyf_dy[ row_H_l ][ j + nsurf * 4 ] = 2.6 * exp( y_net[ j + nsurf * 4 ] );
    }
}

} // namespace nf
