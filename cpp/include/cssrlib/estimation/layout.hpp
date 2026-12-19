#pragma once

#include "cssrlib/domain/enums.hpp"
#include "cssrlib/domain/structs.hpp"

namespace cssrlib::estimation {

struct StateLayout {
    int pmode = 1;
    int nf = 2;
    int ntrop = 0;
    int niono = 0;
    int maxsat = domain::MAXSAT;
    int npos = 6;
    int na = 6;
    int nq = 6;
    int nx = 6 + domain::MAXSAT * 2;

    StateLayout() = default;
    StateLayout(int pmode_in, int nf_in, int ntrop_in, int niono_in,
                int maxsat_in = domain::MAXSAT)
        : pmode(pmode_in),
          nf(nf_in),
          ntrop(ntrop_in),
          niono(niono_in),
          maxsat(maxsat_in),
          npos(pmode_in == 0 ? 3 : 6),
          na(npos + ntrop_in + niono_in),
          nq(na),
          nx(na + maxsat_in * nf_in) {}

    void apply_to(domain::Nav& nav) const {
        nav.flt.ntrop = ntrop;
        nav.flt.niono = niono;
        nav.flt.na = na;
        nav.flt.nq = nq;
        nav.flt.nx = nx;
    }

    int tropo(int na_in = -1) const {
        const int a = (na_in < 0) ? na : na_in;
        return a - niono - ntrop;
    }

    int iono(int sat, int na_in = -1) const {
        const int a = (na_in < 0) ? na : na_in;
        return a - niono + sat - 1;
    }

    int ambiguity(int sat, int f, int na_in = -1) const {
        const int a = (na_in < 0) ? na : na_in;
        return a + maxsat * f + sat - 1;
    }
};

}  // namespace cssrlib::estimation
