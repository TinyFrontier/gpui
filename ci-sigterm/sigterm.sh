# sigterm.sh <x11|wayland|headless> <base bin> <fix bin>
export LIBGL_ALWAYS_SOFTWARE=1 XDG_RUNTIME_DIR=$(mktemp -d); unset DISPLAY WAYLAND_DISPLAY; extra=
case $1 in
  x11) Xvfb :77 -screen 0 1024x768x24 >/dev/null 2>&1 & export DISPLAY=:77; sleep 2;;
  wayland) WLR_BACKENDS=headless WLR_LIBINPUT_NO_DEVICES=1 WLR_RENDERER=pixman sway -c /dev/null >/tmp/sway.log 2>&1 & sleep 4; export WAYLAND_DISPLAY=$(basename "$(ls $XDG_RUNTIME_DIR/wayland-? | head -1)");;
  headless) extra=headless;;
esac
for mode in once twice launch quitting slow hang child after; do for v in base fix; do
  ( bin=$2; [ $v = fix ] && bin=$3
    s=$(date +%s.%N); timeout -s KILL 60 $bin $mode $extra > /tmp/$1.$mode.$v 2>/tmp/$1.$mode.$v.err; c=$?
    printf '%s %s %s: exit %s after %.1f s: %s\n' $1 $mode $v $c $(echo "$(date +%s.%N)-$s" | bc) "$(tr '\n\t' '; ' < /tmp/$1.$mode.$v)" > /tmp/$1.$mode.$v.res ) &
done; done
sleep 58; cat /tmp/$1.*.res; grep -hE 'panick|SIGTERM' /tmp/$1.*.err | sort | uniq -c; [ $(cat /tmp/$1.*.res | wc -l) = 16 ]
