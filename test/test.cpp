//
// This file is released under the terms of the MIT License as detailed in the
// LICENSE.txt file which accompanies this software.
//

#include <cstdio>

#include "test_neuralfoil.h"
#include "test_cst.h"
#include "test_matsolve.h"
#include "test_threads.h"


int main()
{
    bool pass = true;

    pass = test_neuralfoil();

    if ( !pass )
    {
        printf( "Neuralfoil test failed!\n" );
    }

    if ( !test_cst() )
    {
        printf( "CST test failed!\n" );
        pass = false;
    }

    if ( !test_matsolve() )
    {
        printf( "Linear algebra test failed!\n" );
        pass = false;
    }

    if ( !test_threads() )
    {
        printf( "Threads test failed!\n" );
        pass = false;
    }

    // test_cst_converge();

    return pass ? 0 : 1;
}
