set -e
cd ~/reddit-nlp-ml
for t in comments submissions; do
  pre=$([ $t = comments ] && echo RC || echo RS)
  for m in 2023-06 2023-07 2023-08 2023-09 2023-10 2023-11 2023-12 2024-01 2024-02 2024-03 2024-04 2024-05 2024-06 2024-07; do
    y=${m%-*}; mm=${m#*-}; d=subset/$t/yyyy=$y/mm=$mm; mkdir -p $d
    [ -f $d/part.parquet ] || aws s3 cp --only-show-errors --request-payer requester s3://adg-reddit-data/parquet/$t/yyyy=$y/mm=$mm/${t}_${pre}_$m.zst_1.parquet $d/part.parquet
  done
done
du -sh subset; echo SUBSET_DONE
