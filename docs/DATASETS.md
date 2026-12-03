# Source datasets

PhysioToM is built from eight public datasets. Request or download each one from its owners and accept their terms. Then
set the paths in `configs/paths.yaml`.

- Only **contact physiological signals**, self-reports and stimulus information are read.
- EEG, EOG, eye gaze, head movement, face video and accelerometer data are never loaded, even where a dataset includes them.
- Nothing derived from these datasets may be redistributed. That includes the `work_dir`, frames and built items.

| Key | Dataset | Access and terms | Used in |
|---|---|---|---|
| `mahnob` | MAHNOB-HCI (Soleymani et al. 2012) | EULA, https://mahnob-db.eu/hci-tagging/ | Tasks 1, 2, 3 |
| `case` | CASE (Sharma et al. 2019) | https://gitlab.com/karan-shr/case_dataset (data on figshare) | Tasks 1, 2, 3 |
| `amigos` | AMIGOS (Miranda-Correa et al. 2021) | EULA, https://www.eecs.qmul.ac.uk/mmv/datasets/amigos/ | Tasks 1, 2 |
| `deap` | DEAP (Koelstra et al. 2012) | EULA, https://www.eecs.qmul.ac.uk/mmv/datasets/deap/ | Task 1; Task 2 development only |
| `popane` | POPANE (Behnke et al. 2022) | OSF, https://osf.io/94bpx/ | Task 1 |
| `wesad` | WESAD (Schmidt et al. 2018) | non-commercial research use, https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html | Task 1 |
| `ceap` | CEAP-360VR (Xue et al. 2021) | CC BY-NC 4.0, https://github.com/cwi-dis/CEAP-360VR-Dataset | Tasks 2, 3 |
| `avdos` | AVDOS-VR (Gnacek et al. 2024) | data CC0, videos CC BY 4.0 (figshare files 41525985 and 50355897) | Tasks 2, 3 |

## Folder layout each loader expects

```
datasets.mahnob  ->  Sessions/<id>/session.xml + Sessions/<id>/*.bdf      (emotion-elicitation sessions)
                     MediaFiles/*.avi                                       (stimulus clips, for frames)
datasets.case    ->  physiological/sub<N>_DAQ.txt
                     annotations/sub<N>_joystick.txt
                     metadata/videos_duration.txt, metadata/seqs_order.txt
datasets.amigos  ->  original/Data_Original_P<NN>.mat
                     preprocessed/Data_Preprocessed_P<NN>.mat              (self-assessment labels)
                     meta/Video_List.xlsx                                   (titles and durations)
datasets.deap    ->  s<NN>.bdf                                              (original BDF recordings)
                     participant_ratings.csv, video_list.csv                (same folder, or ../deap_meta/)
datasets.popane  ->  <Film>.zip for the 21 films (Amusement1.zip ... Tenderness2.zip, Neutral1-7.zip), Baselines.zip
datasets.wesad   ->  S<N>/S<N>.pkl                                          (or WESAD/S<N>/S<N>.pkl)
datasets.ceap    ->  CEAP-360VR/5_PhysioData/{Transformed,Raw}/
                     CEAP-360VR/3_AnnotationData/Transformed/
                     .../VideoInfo.json                                     (4_BehaviorData is never read)
datasets.avdos   ->  Dataset_AVDOSVR_postprocessed.csv                      (the authors' 50-Hz table)
```

## Stimulus videos (frames for Tasks 2 and 3)

- **MAHNOB-HCI.** The 20 clips are part of the dataset (`MediaFiles`). The 4 AMIGOS short videos shared with MAHNOB-HCI
  (IDs 30, 58, 80, 138) reuse these frames. The other AMIGOS clips are given to the model by title.
- **CASE.** The dataset does not include the videos. Six of the eight stimuli can be reconstructed from public uploads.
  Set `videos.case` to a folder that holds either the cut clips (`clips/<name>.mp4`) or the full uploads (`<name>.mp4`,
  which `physiotom frames` cuts):

  | Clip | Source upload (YouTube ID) | Start | Played duration |
  |---|---|---|---|
  | amusing-1 | xlrqaAjBwS4 | 00:00:08 | 185.6 s |
  | amusing-2 | J_lEs4FYkhs (alternative upload; the original is age-restricted; alignment approximate) | 00:00:00 | 172.0 s |
  | boring-1 | qUHLCobRgaE | 00:00:00 | 118.7 s |
  | boring-2 | IC8zogRPogQ | 00:19:05 | 160.1 s |
  | relaxed-1 | tnHlB8aQp3Y | 00:00:00 | 145.1 s |
  | scary-2 | WRqS6pBC42w | 00:01:02 | 143.75 s |

  relaxed-2 and scary-1 have no verifiable copy and are given by title or description only. Only the 6 clips above enter
  Task 3.
- **CEAP-360VR.** Set `videos.ceap` to the folder with `V1-...mp4` ... `V8-...mp4` from the dataset's video repository.
  `physiotom frames` cuts the 1-min excerpts at the documented offsets. The excerpts are unwrapped 360-degree panoramas
  with no audio.
- **AVDOS-VR.** Set `videos.avdos` to the folder with `01.mp4` ... from the authors' video archive. The 30 videos used in VR
  are listed in `physiotom/stimuli.py`.
- **DEAP** stimuli are given by title and artist (from `video_list.csv`). POPANE and WESAD give no context.

## Citations

- Soleymani, M., Lichtenauer, J., Pun, T., & Pantic, M. (2012). A multimodal database for affect recognition and implicit
  tagging. *IEEE Transactions on Affective Computing*, 3(1), 42–55.
- Sharma, K., Castellini, C., van den Broek, E. L., Albu-Schaeffer, A., & Schwenker, F. (2019). A dataset of continuous
  affect annotations and physiological signals for emotion analysis. *Scientific Data*, 6, 196.
- Miranda-Correa, J. A., Abadi, M. K., Sebe, N., & Patras, I. (2021). AMIGOS: A dataset for affect, personality and mood
  research on individuals and groups. *IEEE Transactions on Affective Computing*, 12(2), 479–493.
- Koelstra, S., et al. (2012). DEAP: A database for emotion analysis using physiological signals. *IEEE Transactions on
  Affective Computing*, 3(1), 18–31.
- Behnke, M., et al. (2022). POPANE: Psychophysiology of positive and negative emotions. *Scientific Data*, 9, 10.
- Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018). Introducing WESAD, a multimodal dataset
  for wearable stress and affect detection. *ICMI 2018*.
- Xue, T., El Ali, A., Zhang, T., Ding, G., & Cesar, P. (2021). CEAP-360VR: A continuous physiological and behavioral
  emotion annotation dataset for 360° VR videos. *IEEE Transactions on Multimedia*.
- Gnacek, M., et al. (2024). AVDOS-VR: Affective video database with physiological signals and continuous ratings
  collected remotely in VR. *Scientific Data*.

Check these references against the published versions before you cite them.
