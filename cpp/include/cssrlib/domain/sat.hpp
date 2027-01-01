#pragma once

#include "cssrlib/domain/enums.hpp"

#include <string>
#include <utility>

namespace cssrlib::domain {

int prn2sat(uGNSS sys, int prn);
std::pair<uGNSS, int> sat2prn(int sat);
std::string sat2id(int sat);
int id2sat(const std::string& id);
uGNSS char2sys(char c);
char sys2char(uGNSS sys);

}  // namespace cssrlib::domain
