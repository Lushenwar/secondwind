# GPU results

Written by `python bench/report.py` from the files in `gpu/`. All stages are medians, in ms.
In reread mode one forward pass both rereads the chat and gives the next token, so it cannot be split.

| model and GPU | backup clearly wins from | pause at 16,000 tokens: reread | backup | noticing the crash, in each pause |
|---|---:|---:|---:|---:|
| 0.5B, fp32, one L4 | 1,000 tokens | 3470 ms | 342 ms | 159 ms |
| 0.5B, bf16, one L4 | 4,000 tokens | 812 ms | 245 ms | 154 ms |
| 1.5B, fp32, one L4 | 250 tokens | 7720 ms | 507 ms | 158 ms |
| 1.5B, bf16, one L4 | 2,000 tokens | 1864 ms | 346 ms | 172 ms |
| 3B, bf16, one L4 | 1,000 tokens | 3204 ms | 400 ms | 165 ms |
| 0.5B, fp32, two L4s | 2,000 tokens | 3370 ms | 300 ms | 162 ms |
| 0.5B, bf16, two L4s | 8,000 tokens | 780 ms | 223 ms | 148 ms |
| 0.5B, bf16, one A100 | 16,000 tokens | 334 ms | 228 ms | 160 ms |
| 3B, bf16, one A100 | 4,000 tokens | 934 ms | 328 ms | 176 ms |

### 0.5B, fp32, one L4

4 runs (l4-fp32-1.json, l4-fp32-2.json, l4-fp32-3.json, l4-fp32-4.json), commit 67bdb63e8155. 320 crashes, 0 replies changed.

| tokens | mode | n | pause ms, median (min-max) | detect | restore or reread | first new token | tokens/s | first token of a chat, ms | backup MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | reread | 20 | 189 (174-208) | 157 | 32 | same pass | 36.1 | 31 | - |
| 60 | backup | 20 | 195 (178-230) | 159 | 7 | 29 | 35.4 | 37 | 1.5 |
| 250 | reread | 20 | 195 (182-225) | 159 | 36 | same pass | 36.1 | 32 | - |
| 250 | backup | 20 | 201 (182-248) | 162 | 7 | 29 | 36.0 | 38 | 6.2 |
| 500 | reread | 20 | 213 (197-269) | 164 | 49 | same pass | 36.4 | 47 | - |
| 500 | backup | 20 | 196 (181-225) | 157 | 9 | 29 | 36.0 | 55 | 12.3 |
| 1000 | reread | 20 | 259 (239-290) | 158 | 101 | same pass | 36.4 | 96 | - |
| 1000 | backup | 20 | 193 (183-228) | 153 | 11 | 29 | 36.1 | 109 | 24.6 |
| 2000 | reread | 20 | 382 (363-402) | 157 | 223 | same pass | 35.6 | 215 | - |
| 2000 | backup | 20 | 208 (189-232) | 155 | 20 | 29 | 35.3 | 235 | 49.2 |
| 4000 | reread | 20 | 646 (637-679) | 161 | 488 | same pass | 35.6 | 484 | - |
| 4000 | backup | 20 | 222 (207-242) | 158 | 34 | 29 | 35.5 | 510 | 98.4 |
| 8000 | reread | 20 | 1417 (1367-1464) | 164 | 1254 | same pass | 24.9 | 1246 | - |
| 8000 | backup | 20 | 257 (245-296) | 159 | 54 | 43 | 24.9 | 1298 | 196.7 |
| 16000 | reread | 20 | 3470 (3419-3561) | 160 | 3309 | same pass | 14.4 | 3261 | - |
| 16000 | backup | 20 | 342 (323-361) | 166 | 100 | 74 | 14.4 | 3390 | 393.5 |

### 0.5B, bf16, one L4

4 runs (l4-bf16-1.json, l4-bf16-2.json, l4-bf16-3.json, l4-bf16-4.json), commit 67bdb63e8155. 320 crashes, 0 replies changed.

| tokens | mode | n | pause ms, median (min-max) | detect | restore or reread | first new token | tokens/s | first token of a chat, ms | backup MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | reread | 20 | 189 (169-208) | 149 | 39 | same pass | 35.4 | 33 | - |
| 60 | backup | 20 | 192 (182-228) | 153 | 7 | 32 | 34.3 | 38 | 0.7 |
| 250 | reread | 20 | 197 (182-236) | 155 | 43 | same pass | 34.7 | 32 | - |
| 250 | backup | 20 | 194 (179-263) | 153 | 7 | 32 | 34.3 | 41 | 3.1 |
| 500 | reread | 20 | 191 (175-237) | 154 | 36 | same pass | 34.8 | 32 | - |
| 500 | backup | 20 | 188 (178-211) | 150 | 8 | 29 | 35.1 | 38 | 6.2 |
| 1000 | reread | 20 | 184 (171-262) | 150 | 32 | same pass | 34.8 | 32 | - |
| 1000 | backup | 20 | 189 (173-242) | 150 | 9 | 29 | 34.4 | 43 | 12.3 |
| 2000 | reread | 20 | 197 (187-246) | 149 | 47 | same pass | 34.9 | 42 | - |
| 2000 | backup | 20 | 202 (181-243) | 156 | 15 | 29 | 34.3 | 53 | 24.6 |
| 4000 | reread | 20 | 266 (247-337) | 152 | 115 | same pass | 35.0 | 106 | - |
| 4000 | backup | 20 | 211 (193-226) | 154 | 23 | 29 | 34.0 | 125 | 49.2 |
| 8000 | reread | 20 | 417 (392-490) | 159 | 259 | same pass | 34.7 | 249 | - |
| 8000 | backup | 20 | 219 (203-241) | 156 | 33 | 30 | 34.2 | 288 | 98.4 |
| 16000 | reread | 20 | 812 (776-844) | 157 | 653 | same pass | 34.8 | 650 | - |
| 16000 | backup | 20 | 245 (230-269) | 157 | 56 | 31 | 34.4 | 720 | 196.9 |

### 1.5B, fp32, one L4

2 runs (1.5B-fp32-1.json, 1.5B-fp32-2.json), commit 67bdb63e8155. 160 crashes, 0 replies changed.

| tokens | mode | n | pause ms, median (min-max) | detect | restore or reread | first new token | tokens/s | first token of a chat, ms | backup MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | reread | 10 | 215 (201-256) | 157 | 58 | same pass | 30.0 | 41 | - |
| 60 | backup | 10 | 207 (192-242) | 163 | 8 | 36 | 29.7 | 44 | 3.4 |
| 250 | reread | 10 | 263 (251-273) | 157 | 105 | same pass | 30.1 | 96 | - |
| 250 | backup | 10 | 201 (195-212) | 156 | 9 | 37 | 30.0 | 101 | 14.3 |
| 500 | reread | 10 | 346 (337-357) | 159 | 187 | same pass | 30.3 | 189 | - |
| 500 | backup | 10 | 207 (193-222) | 157 | 12 | 38 | 29.9 | 197 | 28.7 |
| 1000 | reread | 10 | 505 (492-519) | 161 | 340 | same pass | 29.6 | 344 | - |
| 1000 | backup | 10 | 214 (205-229) | 157 | 17 | 40 | 29.3 | 360 | 57.4 |
| 2000 | reread | 10 | 871 (853-898) | 153 | 714 | same pass | 26.6 | 723 | - |
| 2000 | backup | 10 | 238 (229-265) | 160 | 33 | 44 | 26.5 | 756 | 114.7 |
| 4000 | reread | 10 | 1705 (1685-1739) | 156 | 1550 | same pass | 19.8 | 1554 | - |
| 4000 | backup | 10 | 275 (268-298) | 158 | 61 | 58 | 19.9 | 1610 | 229.4 |
| 8000 | reread | 10 | 3611 (3574-3663) | 158 | 3455 | same pass | 14.0 | 3398 | - |
| 8000 | backup | 10 | 355 (336-371) | 162 | 109 | 81 | 14.0 | 3511 | 458.9 |
| 16000 | reread | 10 | 7720 (7648-7816) | 158 | 7564 | same pass | 8.6 | 7483 | - |
| 16000 | backup | 10 | 507 (490-530) | 169 | 204 | 131 | 8.5 | 7807 | 917.8 |

### 1.5B, bf16, one L4

2 runs (1.5B-bf16-1.json, 1.5B-bf16-2.json), commit 67bdb63e8155. 160 crashes, 10 replies changed.

| tokens | mode | n | pause ms, median (min-max) | detect | restore or reread | first new token | tokens/s | first token of a chat, ms | backup MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | reread | 10 | 221 (206-239) | 167 | 55 | same pass | 29.9 | 38 | - |
| 60 | backup | 10 | 220 (202-245) | 170 | 7 | 41 | 30.0 | 44 | 1.7 |
| 250 | reread | 10 | 242 (231-261) | 169 | 70 | same pass | 30.0 | 39 | - |
| 250 | backup | 10 | 206 (191-262) | 163 | 8 | 35 | 29.9 | 54 | 7.2 |
| 500 | reread | 10 | 212 (192-236) | 172 | 39 | same pass | 28.9 | 38 | - |
| 500 | backup | 10 | 218 (192-238) | 172 | 11 | 35 | 29.5 | 49 | 14.3 |
| 1000 | reread | 10 | 240 (222-262) | 171 | 71 | same pass | 29.8 | 66 | - |
| 1000 | backup | 10 | 213 (199-271) | 164 | 13 | 36 | 29.7 | 79 | 28.7 |
| 2000 | reread | 10 | 325 (306-380) | 178 | 151 | same pass | 29.7 | 143 | - |
| 2000 | backup | 10 | 238 (207-291) | 180 | 22 | 35 | 29.5 | 158 | 57.4 |
| 4000 | reread | 10 | 500 (479-564) | 178 | 320 | same pass | 29.0 | 302 | - |
| 4000 | backup | 10 | 257 (228-326) | 179 | 40 | 36 | 29.5 | 344 | 114.8 |
| 8000 | reread | 10 | 906 (893-992) | 168 | 733 | same pass | 29.6 | 704 | - |
| 8000 | backup | 10 | 272 (255-367) | 169 | 64 | 37 | 29.5 | 785 | 229.5 |
| 16000 | reread | 10 | 1864 (1835-1922) | 174 | 1696 | same pass | 25.0 | 1644 | - |
| 16000 | backup | 10 | 346 (319-360) | 179 | 115 | 50 | 24.8 | 1791 | 459.0 |

### 3B, bf16, one L4

2 runs (3B-bf16-1.json, 3B-bf16-2.json), commit 67bdb63e8155. 160 crashes, 0 replies changed.

| tokens | mode | n | pause ms, median (min-max) | detect | restore or reread | first new token | tokens/s | first token of a chat, ms | backup MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | reread | 10 | 229 (198-237) | 164 | 62 | same pass | 23.7 | 47 | - |
| 60 | backup | 10 | 225 (202-262) | 170 | 8 | 49 | 23.4 | 51 | 2.2 |
| 250 | reread | 10 | 235 (218-258) | 164 | 69 | same pass | 23.7 | 48 | - |
| 250 | backup | 10 | 219 (202-241) | 165 | 8 | 44 | 23.1 | 57 | 9.2 |
| 500 | reread | 10 | 248 (233-332) | 169 | 81 | same pass | 23.2 | 67 | - |
| 500 | backup | 10 | 214 (201-366) | 159 | 10 | 44 | 23.2 | 73 | 18.4 |
| 1000 | reread | 10 | 309 (289-323) | 164 | 144 | same pass | 23.4 | 140 | - |
| 1000 | backup | 10 | 222 (213-278) | 165 | 13 | 44 | 23.4 | 157 | 36.9 |
| 2000 | reread | 10 | 454 (428-503) | 169 | 290 | same pass | 23.5 | 281 | - |
| 2000 | backup | 10 | 236 (226-251) | 164 | 23 | 44 | 23.5 | 302 | 73.8 |
| 4000 | reread | 10 | 765 (729-804) | 163 | 603 | same pass | 23.7 | 587 | - |
| 4000 | backup | 10 | 261 (245-272) | 165 | 44 | 45 | 23.4 | 631 | 147.5 |
| 8000 | reread | 10 | 1533 (1482-1568) | 165 | 1363 | same pass | 21.6 | 1342 | - |
| 8000 | backup | 10 | 297 (281-328) | 163 | 78 | 57 | 21.4 | 1420 | 295.0 |
| 16000 | reread | 10 | 3204 (3164-3318) | 165 | 3047 | same pass | 14.3 | 3033 | - |
| 16000 | backup | 10 | 400 (387-459) | 169 | 142 | 86 | 14.2 | 3202 | 590.1 |

### 0.5B, fp32, two L4s

2 runs (2l4-fp32-1.json, 2l4-fp32-2.json), commit 67bdb63e8155. 160 crashes, 0 replies changed.

| tokens | mode | n | pause ms, median (min-max) | detect | restore or reread | first new token | tokens/s | first token of a chat, ms | backup MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | reread | 10 | 196 (173-244) | 163 | 31 | same pass | 38.1 | 30 | - |
| 60 | backup | 10 | 191 (178-209) | 159 | 4 | 28 | 37.5 | 35 | 1.5 |
| 250 | reread | 10 | 191 (185-235) | 157 | 33 | same pass | 37.9 | 31 | - |
| 250 | backup | 10 | 199 (191-246) | 165 | 6 | 29 | 37.8 | 37 | 6.2 |
| 500 | reread | 10 | 207 (198-227) | 160 | 47 | same pass | 37.4 | 47 | - |
| 500 | backup | 10 | 195 (172-215) | 157 | 6 | 29 | 37.7 | 54 | 12.3 |
| 1000 | reread | 10 | 253 (232-291) | 161 | 93 | same pass | 38.1 | 95 | - |
| 1000 | backup | 10 | 205 (191-277) | 167 | 9 | 29 | 37.8 | 105 | 24.6 |
| 2000 | reread | 10 | 372 (350-422) | 162 | 209 | same pass | 37.5 | 211 | - |
| 2000 | backup | 10 | 209 (189-237) | 163 | 13 | 29 | 36.8 | 230 | 49.2 |
| 4000 | reread | 10 | 637 (620-695) | 160 | 475 | same pass | 37.0 | 470 | - |
| 4000 | backup | 10 | 211 (198-247) | 160 | 21 | 29 | 36.8 | 511 | 98.4 |
| 8000 | reread | 10 | 1375 (1357-1393) | 161 | 1212 | same pass | 25.1 | 1204 | - |
| 8000 | backup | 10 | 247 (226-276) | 169 | 33 | 41 | 25.1 | 1277 | 196.7 |
| 16000 | reread | 10 | 3370 (3281-3502) | 157 | 3202 | same pass | 14.5 | 3201 | - |
| 16000 | backup | 10 | 300 (279-318) | 165 | 59 | 73 | 14.5 | 3319 | 393.5 |

### 0.5B, bf16, two L4s

2 runs (2l4-bf16-1.json, 2l4-bf16-2.json), commit 67bdb63e8155. 160 crashes, 0 replies changed.

| tokens | mode | n | pause ms, median (min-max) | detect | restore or reread | first new token | tokens/s | first token of a chat, ms | backup MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | reread | 10 | 184 (172-211) | 143 | 40 | same pass | 36.1 | 31 | - |
| 60 | backup | 10 | 191 (170-214) | 155 | 4 | 32 | 35.8 | 38 | 0.7 |
| 250 | reread | 10 | 188 (173-247) | 146 | 41 | same pass | 36.1 | 32 | - |
| 250 | backup | 10 | 187 (173-209) | 146 | 6 | 33 | 35.6 | 37 | 3.1 |
| 500 | reread | 10 | 181 (164-205) | 147 | 33 | same pass | 35.6 | 33 | - |
| 500 | backup | 10 | 189 (162-259) | 151 | 5 | 29 | 35.5 | 36 | 6.2 |
| 1000 | reread | 10 | 182 (166-222) | 151 | 32 | same pass | 35.5 | 31 | - |
| 1000 | backup | 10 | 184 (168-224) | 146 | 6 | 29 | 35.6 | 39 | 12.3 |
| 2000 | reread | 10 | 187 (179-799) | 144 | 42 | same pass | 36.0 | 41 | - |
| 2000 | backup | 10 | 187 (172-226) | 147 | 10 | 29 | 35.5 | 51 | 24.6 |
| 4000 | reread | 10 | 264 (234-296) | 152 | 109 | same pass | 35.9 | 101 | - |
| 4000 | backup | 10 | 197 (176-277) | 152 | 14 | 29 | 35.4 | 122 | 49.2 |
| 8000 | reread | 10 | 401 (381-427) | 152 | 246 | same pass | 36.0 | 240 | - |
| 8000 | backup | 10 | 202 (185-249) | 153 | 20 | 30 | 35.5 | 276 | 98.4 |
| 16000 | reread | 10 | 780 (762-826) | 147 | 638 | same pass | 35.8 | 629 | - |
| 16000 | backup | 10 | 223 (199-261) | 150 | 37 | 31 | 35.3 | 699 | 196.9 |

### 0.5B, bf16, one A100

1 runs (a100-0.5B-bf16.json), commit 67bdb63e8155. 80 crashes, 0 replies changed.

| tokens | mode | n | pause ms, median (min-max) | detect | restore or reread | first new token | tokens/s | first token of a chat, ms | backup MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | reread | 10 | 220 (205-327) | 161 | 56 | same pass | 46.0 | 33 | - |
| 250 | backup | 10 | 193 (182-229) | 162 | 6 | 25 | 46.5 | 29 | 3.1 |
| 1000 | reread | 10 | 192 (182-201) | 168 | 24 | same pass | 46.4 | 25 | - |
| 1000 | backup | 10 | 196 (180-221) | 165 | 8 | 22 | 46.1 | 32 | 12.3 |
| 4000 | reread | 10 | 213 (201-286) | 154 | 55 | same pass | 47.3 | 48 | - |
| 4000 | backup | 10 | 200 (186-477) | 157 | 22 | 22 | 45.9 | 60 | 49.2 |
| 16000 | reread | 10 | 334 (324-465) | 151 | 184 | same pass | 46.6 | 194 | - |
| 16000 | backup | 10 | 228 (215-241) | 151 | 52 | 23 | 45.8 | 272 | 196.9 |

### 3B, bf16, one A100

1 runs (a100-3B-bf16.json), commit 67bdb63e8155. 80 crashes, 0 replies changed.

| tokens | mode | n | pause ms, median (min-max) | detect | restore or reread | first new token | tokens/s | first token of a chat, ms | backup MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | reread | 10 | 221 (199-253) | 179 | 37 | same pass | 32.2 | 36 | - |
| 250 | backup | 10 | 210 (200-240) | 171 | 6 | 31 | 32.5 | 39 | 9.2 |
| 1000 | reread | 10 | 221 (214-234) | 173 | 47 | same pass | 32.0 | 48 | - |
| 1000 | backup | 10 | 213 (202-239) | 170 | 10 | 31 | 32.4 | 57 | 36.9 |
| 4000 | reread | 10 | 338 (315-372) | 174 | 164 | same pass | 32.6 | 157 | - |
| 4000 | backup | 10 | 247 (216-273) | 181 | 29 | 32 | 32.4 | 182 | 147.5 |
| 16000 | reread | 10 | 934 (902-1004) | 186 | 742 | same pass | 32.9 | 739 | - |
| 16000 | backup | 10 | 328 (286-361) | 197 | 86 | 32 | 32.6 | 829 | 590.1 |
