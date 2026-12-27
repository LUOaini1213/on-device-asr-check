# Both main runs one after the other, each followed by listening and counting on the tuning set.
#   bash large/colab/runs.sh 0.0002
date; bash large/colab/main.sh main-1 "$1" 1; bash large/colab/finish.sh main-1
date; bash large/colab/main.sh main-3 "$1" 3; bash large/colab/finish.sh main-3
date
