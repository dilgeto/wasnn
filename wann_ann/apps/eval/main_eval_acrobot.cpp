// wann_acrobot_eval – evaluate a trained network on Acrobot (see wann::evalMain for options).
#include "wann/AnnAcrobotTask.h"
#include "wann/Driver.h"
int main(int argc, char* argv[]) {
    return wann::evalMain<wann::AnnAcrobotTask>(argc, argv,
        {"ann_acrobot", "ANN Acrobot", "p/acrobot_ann.json", "ann_acrobot"});
}
