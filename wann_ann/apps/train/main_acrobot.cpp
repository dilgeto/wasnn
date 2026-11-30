// wann_acrobot – WANN evolution of classical ANNs + rl-tools Acrobot.
#include "wann/AnnAcrobotTask.h"
#include "wann/Driver.h"
int main(int argc, char* argv[]) {
    return wann::trainMain<wann::AnnAcrobotTask>(argc, argv,
        {"ann_acrobot", "ANN Acrobot", "p/acrobot_ann.json", "ann_acrobot"});
}
