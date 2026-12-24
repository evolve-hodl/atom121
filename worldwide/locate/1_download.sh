#!/bin/bash
# Site search, step 1: about 2.5 GB of downloads into the folder given. None of the sources needs an account.
# cells_0.1deg.npz (land and built-up land per square) and country_year.csv come from the world view,
# see worldwide/2_land_cover.py. Copy both into the same folder.
set -e
mkdir -p "$1"; cd "$1"
Z=https://zenodo.org/records; N=https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson
get() { [ -s "$2" ] || { curl -fsSL --retry 5 -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
get "$Z/17757266/files/SHIFT_v3_90m_compress.tif?download=1" floodplain.tif
get "$Z/20716759/files/GEM_globcat26.zip?download=1" quakes.zip
get "$Z/20628854/files/ibtracs.ALL.list.v04r01_rfit_merged.csv?download=1" ibtracs.csv
get "$Z/12702261/files/sbtn_son_water_v2_shp.zip?download=1" water.zip
get "$Z/7668424/files/BA.zip?download=1" BA.zip
for i in 1 2 3 4 5; do get "$Z/6420961/files/GRIP4_density_tp$i.zip?download=1" grip$i.zip; unzip -qo grip$i.zip -d grip; done
get "$Z/20558766/files/bloomtopcode_fix.zip?download=1" light.zip
for y in $(seq 2018 2025); do unzip -p light.zip "bloomtopcode_fix/DMSP${y}_bltcfix.tif" > light$y.tif; done
get https://geodata-eu-central-1-kontur-public.s3.amazonaws.com/kontur_datasets/kontur_population_20231101_r6.gpkg.gz kontur.gpkg.gz
for y in 2020 2021 2022; do get "https://s3.us-west-2.amazonaws.com/v6.pm25.global/V6.02.02/GL/CoarseResolution/Annual/V6GL02.02.0p10.CNNPM25.GL.${y}01-${y}12.nc" pm$y.nc; done
for n in land ports railroads railroads_north_america; do get $N/ne_10m_$n.geojson ne_10m_$n.geojson; done
get $N/ne_10m_populated_places.geojson places.geojson
get https://raw.githubusercontent.com/davidmegginson/ourairports-data/main/airports.csv airports.csv
for i in NY.GDP.PCAP.CD NY.GDP.PCAP.PP.CD GOV_WGI_RL.EST; do get "https://api.worldbank.org/v2/country/all/indicator/$i?format=json&per_page=20000&date=2018:2026" wb_$i.json; done
unzip -qo quakes.zip -d quakes; unzip -qo water.zip -d water; unzip -qo BA.zip -d ba; gunzip -kf kontur.gpkg.gz
echo "Now run 1_climate.py with the same folder."
