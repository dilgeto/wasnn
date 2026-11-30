// wann_acrobot_eval_weights – evaluate a trained network on Acrobot (see wann::evalWeightsMain for options).
#include "wann/AnnAcrobotTask.h"
#include "wann/Driver.h"
int main(int argc, char* argv[]) {
    return wann::evalWeightsMain<wann::AnnAcrobotTask>(argc, argv,
        {"ann_acrobot", "ANN Acrobot", "p/acrobot_ann.json", "ann_acrobot"});
}
