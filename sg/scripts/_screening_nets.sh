# Network size (--hidden) of each task and variant. A single source for screening_all*.sh and screening_tmux.sh.
# By CONNECTIONS: as many as the wann_snn network (CarTrack 35, Acrobot 44, MountainCar 79).
HID_CON_MC="14 3"; HID_CON_ACROBOT="4 4"; HID_CON_CAR="3 2"
# By NEURONS: as many as the nodes of the wann_snn network without its bias (CarTrack 26, Acrobot 34, MountainCar 36).
HID_NEU_MC="16 15"; HID_NEU_ACROBOT="14 13"; HID_NEU_CAR="8 7"
# By DEFAULT (64x64): the preset's size, not adjusted to the wann_snn network.
HID_64_MC="64 64"; HID_64_ACROBOT="64 64"; HID_64_CAR="64 64"
