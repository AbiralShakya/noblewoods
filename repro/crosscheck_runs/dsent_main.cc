#include "DSENT.h"
#include <iostream>
#include <map>
int main(int c,char**v){ std::map<DSENT::String,DSENT::String> p; std::map<std::string,double> o; DSENT::Model*m=DSENT::initialize(v[1],p); DSENT::run(p,m,o); for(auto&x:o) std::cout<<x.first<<"="<<x.second<<"\n"; return 0;}
