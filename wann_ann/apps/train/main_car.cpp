// wann_car – WANN evolution of classical ANNs + rl-tools CarTrack.
#include "wann/AnnCarTask.h"
#include "wann/Driver.h"
int main(int argc, char* argv[]) {
    return wann::trainMain<wann::AnnCarTask>(argc, argv,
        {"ann_car", "ANN Car (CarTrack)", "p/car_ann.json", "ann_car"});
}
