// wann_car_eval_weights – evaluate a trained network on the car task.
#include "wann/AnnCarTask.h"
#include "wann/Driver.h"
int main(int argc, char* argv[]) {
    return wann::evalWeightsMain<wann::AnnCarTask>(argc, argv,
        {"ann_car", "ANN Car (CarTrack)", "p/car_ann.json", "ann_car"});
}
