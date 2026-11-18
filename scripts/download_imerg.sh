#!/bin/bash

# Target directory for downloaded GPM IMERG HDF5 files
TARGET_DIR="/home/fayol/flood-project/data/raw/imerg"
mkdir -p "$TARGET_DIR"
cd "$TARGET_DIR" || exit 1

GREP_OPTIONS=''

cookiejar=$(mktemp cookies.XXXXXXXXXX)
netrc=$(mktemp netrc.XXXXXXXXXX)
chmod 0600 "$cookiejar" "$netrc"
function finish {
  rm -rf "$cookiejar" "$netrc"
}

trap finish EXIT
WGETRC="$wgetrc"

prompt_credentials() {
    echo "=========================================================="
    echo " Enter your Earthdata Login credentials (urs.earthdata.nasa.gov)"
    echo "=========================================================="
    read -p "Username (fayolae): " username
    username=${username:-fayolae}
    read -s -p "Password: " password
    echo "machine urs.earthdata.nasa.gov login $username password $password" >> "$netrc"
    echo "machine data.gesdisc.earthdata.nasa.gov login $username password $password" >> "$netrc"
    echo ""
}

exit_with_error() {
    echo
    echo "Unable to Retrieve Data"
    echo
    echo "$1"
    echo
    exit 1
}

detect_app_approval() {
    echo "Verifying Earthdata authentication with GES DISC..."
    test_url="https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S233000-E235959.1410.V07B.HDF5"
    resp=$(curl -s -b "$cookiejar" -c "$cookiejar" -L --location-trusted --max-redirs 10 --netrc-file "$netrc" "$test_url" -w '%{http_code}' -o /dev/null)
    echo "Server response code: $resp"
    if [ "$resp" != "200" ] && [ "$resp" != "304" ]; then
        exit_with_error "HTTP $resp: Please verify credentials or visit in browser: https://urs.earthdata.nasa.gov/approve_app?client_id=e2WVk8Pw6vhNU4NKeLgahw"
    fi
    echo "Authentication successful!"
}

setup_auth_curl() {
    detect_app_approval
}

setup_auth_wget() {
    touch ~/.netrc
    chmod 0600 ~/.netrc
    cat "$netrc" >> ~/.netrc
}

fetch_urls() {
  setup_auth_curl
  echo "Downloading GPM IMERG granules into $TARGET_DIR..."
  if command -v curl >/dev/null 2>&1; then
      while read -r line; do
        [ -z "$line" ] && continue
        filename="${line##*/}"
        stripped_query_params="${filename%%\?*}"

        if [ -f "$stripped_query_params" ]; then
            echo "Skipping existing: $stripped_query_params"
            continue
        fi

        echo "Fetching $stripped_query_params..."
        curl -f -b "$cookiejar" -c "$cookiejar" -L --location-trusted --netrc-file "$netrc" -g -o "$stripped_query_params" -- "$line" && echo "Saved: $stripped_query_params" || exit_with_error "Command failed with error for $line"
      done
  elif command -v wget >/dev/null 2>&1; then
      setup_auth_wget
      while read -r line; do
        [ -z "$line" ] && continue
        filename="${line##*/}"
        stripped_query_params="${filename%%\?*}"

        if [ -f "$stripped_query_params" ]; then
            echo "Skipping existing: $stripped_query_params"
            continue
        fi

        echo "Fetching $stripped_query_params..."
        wget --load-cookies "$cookiejar" --save-cookies "$cookiejar" --output-document "$stripped_query_params" --keep-session-cookies -- "$line" && echo "Saved: $stripped_query_params" || exit_with_error "Command failed with error for $line"
      done
  else
      exit_with_error "Error: Could not find curl or wget"
  fi
}

fetch_urls <<'EDSCEOF'
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S233000-E235959.1410.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S230000-E232959.1380.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S223000-E225959.1350.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S220000-E222959.1320.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S213000-E215959.1290.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S210000-E212959.1260.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S203000-E205959.1230.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S200000-E202959.1200.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S193000-E195959.1170.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S190000-E192959.1140.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S183000-E185959.1110.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S180000-E182959.1080.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S173000-E175959.1050.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S170000-E172959.1020.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S163000-E165959.0990.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S160000-E162959.0960.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S153000-E155959.0930.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S150000-E152959.0900.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S143000-E145959.0870.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S140000-E142959.0840.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S133000-E135959.0810.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S130000-E132959.0780.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/230/3B-HHR.MS.MRG.3IMERG.20180818-S123000-E125959.0750.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S233000-E235959.1410.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S230000-E232959.1380.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S223000-E225959.1350.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S220000-E222959.1320.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S213000-E215959.1290.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S210000-E212959.1260.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S203000-E205959.1230.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S200000-E202959.1200.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S193000-E195959.1170.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S190000-E192959.1140.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S183000-E185959.1110.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S180000-E182959.1080.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S173000-E175959.1050.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S170000-E172959.1020.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S163000-E165959.0990.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S160000-E162959.0960.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S153000-E155959.0930.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S150000-E152959.0900.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S143000-E145959.0870.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S140000-E142959.0840.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S133000-E135959.0810.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S130000-E132959.0780.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S123000-E125959.0750.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S120000-E122959.0720.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S113000-E115959.0690.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S110000-E112959.0660.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S103000-E105959.0630.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S100000-E102959.0600.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S093000-E095959.0570.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S090000-E092959.0540.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S083000-E085959.0510.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S080000-E082959.0480.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S073000-E075959.0450.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S070000-E072959.0420.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S063000-E065959.0390.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S060000-E062959.0360.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S053000-E055959.0330.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S050000-E052959.0300.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S043000-E045959.0270.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S040000-E042959.0240.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S033000-E035959.0210.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S030000-E032959.0180.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S023000-E025959.0150.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S020000-E022959.0120.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S013000-E015959.0090.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S010000-E012959.0060.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S003000-E005959.0030.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/229/3B-HHR.MS.MRG.3IMERG.20180817-S000000-E002959.0000.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S233000-E235959.1410.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S230000-E232959.1380.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S223000-E225959.1350.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S220000-E222959.1320.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S213000-E215959.1290.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S210000-E212959.1260.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S203000-E205959.1230.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S200000-E202959.1200.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S193000-E195959.1170.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S190000-E192959.1140.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S183000-E185959.1110.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S180000-E182959.1080.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S173000-E175959.1050.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S170000-E172959.1020.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S163000-E165959.0990.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S160000-E162959.0960.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S153000-E155959.0930.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S150000-E152959.0900.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S143000-E145959.0870.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S140000-E142959.0840.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S133000-E135959.0810.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S130000-E132959.0780.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S123000-E125959.0750.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S120000-E122959.0720.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S113000-E115959.0690.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S110000-E112959.0660.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S103000-E105959.0630.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S100000-E102959.0600.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S093000-E095959.0570.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S090000-E092959.0540.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S083000-E085959.0510.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S080000-E082959.0480.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S073000-E075959.0450.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S070000-E072959.0420.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S063000-E065959.0390.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S060000-E062959.0360.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S053000-E055959.0330.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S050000-E052959.0300.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S043000-E045959.0270.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S040000-E042959.0240.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S033000-E035959.0210.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S030000-E032959.0180.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S023000-E025959.0150.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S020000-E022959.0120.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S013000-E015959.0090.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S010000-E012959.0060.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S003000-E005959.0030.V07B.HDF5
https://data.gesdisc.earthdata.nasa.gov/data/GPM_L3/GPM_3IMERGHH.07/2018/228/3B-HHR.MS.MRG.3IMERG.20180816-S000000-E002959.0000.V07B.HDF5
EDSCEOF
