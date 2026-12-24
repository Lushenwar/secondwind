# GPU results

Written by `python bench/report.py` from the files in `gpu/`. All stages are medians, in ms.
In reread mode one forward pass both rereads the chat and gives the next token, so it cannot be split.

| model and GPU | backup clearly wins from | pause at 16,000 tokens: reread | backup | noticing the crash, in each pause |
|---|---:|---:|---:|---:|
| 0.5B, fp32, one L4 | 1,000 tokens | 3329 ms | 148 ms | 1 ms |
| 0.5B, bf16, one L4 | 4,000 tokens | 661 ms | 93 ms | 1 ms |
| 1.5B, fp32, one L4 | 250 tokens | 7720 ms | 507 ms | 158 ms |
| 1.5B, bf16, one L4 | 2,000 tokens | 1864 ms | 346 ms | 172 ms |
| 3B, bf16, one L4 | 1,000 tokens | 3204 ms | 400 ms | 165 ms |
| 0.5B, fp32, two L4s | 2,000 tokens | 3370 ms | 300 ms | 162 ms |
| 0.5B, bf16, two L4s | 8,000 tokens | 780 ms | 223 ms | 148 ms |
| 0.5B, bf16, one A100 | 16,000 tokens | 334 ms | 228 ms | 160 ms |
| 3B, bf16, one A100 | 4,000 tokens | 934 ms | 328 ms | 176 ms |

### 0.5B, fp32, one L4

4 runs (one-fp32-21.json, one-fp32-22.json, one-fp32-23.json, one-fp32-24.json), commit 15c4f9df95a2. 320 crashes, 0 replies changed.

| tokens | mode | n | pause ms, median (min-max) | detect | restore or reread | first new token | tokens/s | first token of a chat, ms | backup MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | reread | 20 | 38 (36-43) | 1 | 36 | same pass | 34.0 | 35 | - |
| 60 | backup | 20 | 60 (56-74) | 1 | 5 | 53 | 33.7 | 39 | 1.5 |
| 250 | reread | 20 | 44 (39-94) | 2 | 40 | same pass | 34.1 | 37 | - |
| 250 | backup | 20 | 61 (57-76) | 1 | 6 | 53 | 32.7 | 46 | 6.2 |
| 500 | reread | 20 | 53 (49-109) | 1 | 52 | same pass | 34.4 | 51 | - |
| 500 | backup | 20 | 65 (59-138) | 1 | 9 | 53 | 33.6 | 60 | 12.3 |
| 1000 | reread | 20 | 105 (99-119) | 1 | 104 | same pass | 34.7 | 98 | - |
| 1000 | backup | 20 | 74 (66-86) | 1 | 14 | 56 | 33.5 | 111 | 24.6 |
| 2000 | reread | 20 | 227 (216-235) | 1 | 224 | same pass | 33.8 | 221 | - |
| 2000 | backup | 20 | 72 (62-81) | 2 | 13 | 55 | 33.9 | 238 | 49.2 |
| 4000 | reread | 20 | 495 (475-517) | 1 | 492 | same pass | 34.1 | 482 | - |
| 4000 | backup | 20 | 77 (74-139) | 2 | 21 | 56 | 33.6 | 519 | 98.4 |
| 8000 | reread | 20 | 1268 (1229-1313) | 1 | 1265 | same pass | 28.2 | 1227 | - |
| 8000 | backup | 20 | 93 (86-146) | 1 | 37 | 54 | 27.8 | 1290 | 196.7 |
| 16000 | reread | 20 | 3329 (3209-3471) | 2 | 3326 | same pass | 17.0 | 3285 | - |
| 16000 | backup | 20 | 148 (139-162) | 2 | 67 | 77 | 16.9 | 3399 | 393.5 |

### 0.5B, bf16, one L4

4 runs (one-bf16-21.json, one-bf16-22.json, one-bf16-23.json, one-bf16-24.json), commit 15c4f9df95a2. 320 crashes, 0 replies changed.

| tokens | mode | n | pause ms, median (min-max) | detect | restore or reread | first new token | tokens/s | first token of a chat, ms | backup MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60 | reread | 20 | 46 (42-53) | 2 | 44 | same pass | 35.3 | 34 | - |
| 60 | backup | 20 | 52 (49-68) | 1 | 5 | 45 | 34.5 | 43 | 0.7 |
| 250 | reread | 20 | 48 (45-56) | 1 | 46 | same pass | 34.5 | 38 | - |
| 250 | backup | 20 | 53 (49-64) | 1 | 5 | 45 | 33.8 | 44 | 3.1 |
| 500 | reread | 20 | 51 (44-101) | 1 | 48 | same pass | 34.6 | 37 | - |
| 500 | backup | 20 | 58 (53-124) | 1 | 7 | 49 | 33.8 | 43 | 6.2 |
| 1000 | reread | 20 | 49 (45-117) | 1 | 47 | same pass | 34.8 | 38 | - |
| 1000 | backup | 20 | 60 (55-74) | 1 | 9 | 49 | 33.9 | 47 | 12.3 |
| 2000 | reread | 20 | 54 (49-128) | 1 | 52 | same pass | 34.9 | 46 | - |
| 2000 | backup | 20 | 64 (60-72) | 2 | 13 | 49 | 34.0 | 58 | 24.6 |
| 4000 | reread | 20 | 113 (108-160) | 1 | 111 | same pass | 34.4 | 110 | - |
| 4000 | backup | 20 | 64 (58-76) | 1 | 13 | 49 | 34.0 | 133 | 49.2 |
| 8000 | reread | 20 | 267 (253-322) | 1 | 264 | same pass | 34.0 | 254 | - |
| 8000 | backup | 20 | 72 (68-87) | 1 | 20 | 49 | 33.7 | 292 | 98.4 |
| 16000 | reread | 20 | 661 (644-762) | 1 | 657 | same pass | 34.4 | 656 | - |
| 16000 | backup | 20 | 93 (84-164) | 2 | 38 | 50 | 33.6 | 715 | 196.9 |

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

## Many chats at once

All chats are being written when their worker is killed, just after a token of the last chat to get its eighth.
The longest silence of a chat is the longest time without a token from its last one before the crash to its end.
Stages are medians over all chats, in ms. "Ready" means that the backup is loaded, or that a chat without one has its room. The first new token includes waiting for other chats.
Chats of one crash are not independent samples, so the number of crashes is what counts.

### 0.5B, fp32, one L4, 250, 1,000 and 4,000 tokens mixed

2 runs (many-fp32-mix-1.json, many-fp32-mix-2.json), commit 15c4f9df95a2, in 2 containers. 0 planned trials did not fit in the time.

| chats | mode | crashes | longest silence ms: median chat | worst chat of a crash, median (highest) | tokens/s, all chats | the same, prompts included | backup MB | GPU MB added |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 15 | reread | 20 | 2529 | 3339 (3501) | 475 | 173 | - | 1852 |
| 15 | backup | 20 | 313 | 418 (487) | 452 | 165 | 666 | 1940 |

| chats | mode | prompt tokens | first new token after ms, median (min-max) | detect | ready to read or write | first new token | longest silence, median (max) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 15 | reread | 250 | 295 (213-412) | 2 | 117 | 137 | 2517 (2540) |
| 15 | reread | 1,000 | 829 (767-968) | 2 | 118 | 692 | 2517 (2540) |
| 15 | reread | 4,000 | 3339 (3207-3501) | 2 | 118 | 3200 | 3339 (3501) |
| 15 | backup | 250 | 234 (140-318) | 1 | 182 | 45 | 234 (318) |
| 15 | backup | 1,000 | 307 (247-379) | 1 | 256 | 48 | 307 (379) |
| 15 | backup | 4,000 | 417 (365-487) | 1 | 346 | 65 | 417 (487) |

### 0.5B, fp32, one L4, 1,000 tokens each

2 runs (many-fp32-1000-1.json, many-fp32-1000-2.json), commit 15c4f9df95a2, in 2 containers. 0 planned trials did not fit in the time.

| chats | mode | crashes | longest silence ms: median chat | worst chat of a crash, median (highest) | tokens/s, all chats | the same, prompts included | backup MB | GPU MB added |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | reread | 20 | 101 | 101 (109) | 36 | 34 | - | 62 |
| 1 | backup | 20 | 63 | 63 (72) | 35 | 33 | 26 | 110 |
| 4 | reread | 20 | 459 | 459 (503) | 135 | 112 | - | 428 |
| 4 | backup | 20 | 64 | 65 (82) | 126 | 104 | 104 | 358 |
| 8 | reread | 20 | 965 | 965 (1018) | 270 | 190 | - | 886 |
| 8 | backup | 20 | 89 | 89 (221) | 245 | 168 | 208 | 806 |
| 16 | reread | 20 | 1903 | 1903 (1987) | 535 | 280 | - | 1560 |
| 16 | backup | 20 | 206 | 207 (264) | 489 | 255 | 415 | 1648 |

| chats | mode | prompt tokens | first new token after ms, median (min-max) | detect | ready to read or write | first new token | longest silence, median (max) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | reread | 1,000 | 101 (94-109) | 1 | 2 | 96 | 101 (109) |
| 1 | backup | 1,000 | 63 (58-72) | 1 | 8 | 53 | 63 (72) |
| 4 | reread | 1,000 | 459 (434-503) | 2 | 7 | 444 | 459 (503) |
| 4 | backup | 1,000 | 64 (58-82) | 3 | 22 | 40 | 64 (82) |
| 8 | reread | 1,000 | 965 (904-1018) | 1 | 13 | 948 | 965 (1018) |
| 8 | backup | 1,000 | 89 (82-221) | 2 | 36 | 53 | 89 (221) |
| 16 | reread | 1,000 | 1903 (1814-1987) | 2 | 27 | 1864 | 1903 (1987) |
| 16 | backup | 1,000 | 206 (148-264) | 1 | 75 | 113 | 206 (264) |

### 0.5B, fp32, one L4, 4,000 tokens each

2 runs (many-fp32-4000-1.json, many-fp32-4000-2.json), commit 15c4f9df95a2, in 2 containers. 0 planned trials did not fit in the time.

| chats | mode | crashes | longest silence ms: median chat | worst chat of a crash, median (highest) | tokens/s, all chats | the same, prompts included | backup MB | GPU MB added |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | reread | 20 | 488 | 488 (551) | 35 | 28 | - | 406 |
| 1 | backup | 20 | 77 | 77 (82) | 34 | 27 | 100 | 500 |
| 4 | reread | 20 | 2057 | 2057 (2150) | 133 | 66 | - | 1706 |
| 4 | backup | 20 | 114 | 114 (140) | 125 | 62 | 399 | 1366 |
| 8 | reread | 20 | 4124 | 4124 (4218) | 260 | 85 | - | 3318 |
| 8 | backup | 20 | 282 | 282 (408) | 246 | 81 | 798 | 3000 |
| 16 | reread | 20 | 6186 | 8263 (8469) | 507 | 101 | - | 4336 |
| 16 | backup | 20 | 449 | 540 (680) | 478 | 97 | 1596 | 4110 |

| chats | mode | prompt tokens | first new token after ms, median (min-max) | detect | ready to read or write | first new token | longest silence, median (max) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | reread | 4,000 | 488 (477-551) | 1 | 5 | 481 | 488 (551) |
| 1 | backup | 4,000 | 77 (71-82) | 1 | 19 | 55 | 77 (82) |
| 4 | reread | 4,000 | 2057 (1989-2150) | 1 | 15 | 2031 | 2057 (2150) |
| 4 | backup | 4,000 | 114 (104-140) | 2 | 57 | 60 | 114 (140) |
| 8 | reread | 4,000 | 4124 (4002-4218) | 1 | 43 | 4063 | 4124 (4218) |
| 8 | backup | 4,000 | 282 (251-408) | 2 | 119 | 157 | 282 (408) |
| 16 | reread | 4,000 | 6167 (4002-8469) | 2 | 2102 | 4061 | 6186 (8469) |
| 16 | backup | 4,000 | 447 (252-680) | 1 | 360 | 107 | 449 (680) |

### 0.5B, bf16, one L4, 250, 1,000 and 4,000 tokens mixed

2 runs (many-bf16-mix-1.json, many-bf16-mix-2.json), commit 15c4f9df95a2, in 2 containers. 0 planned trials did not fit in the time.

| chats | mode | crashes | longest silence ms: median chat | worst chat of a crash, median (highest) | tokens/s, all chats | the same, prompts included | backup MB | GPU MB added |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 15 | reread | 20 | 689 | 995 (1180) | 454 | 281 | - | 974 |
| 15 | backup | 20 | 228 | 311 (354) | 432 | 265 | 333 | 1022 |

| chats | mode | prompt tokens | first new token after ms, median (min-max) | detect | ready to read or write | first new token | longest silence, median (max) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 15 | reread | 250 | 99 (82-334) | 2 | 61 | 36 | 685 (706) |
| 15 | reread | 1,000 | 311 (257-497) | 1 | 62 | 248 | 685 (706) |
| 15 | reread | 4,000 | 995 (942-1180) | 1 | 62 | 927 | 995 (1180) |
| 15 | backup | 250 | 112 (100-149) | 1 | 70 | 42 | 124 (149) |
| 15 | backup | 1,000 | 228 (159-268) | 1 | 136 | 52 | 228 (268) |
| 15 | backup | 4,000 | 310 (283-354) | 1 | 256 | 53 | 310 (354) |

### 0.5B, bf16, one L4, 1,000 tokens each

2 runs (many-bf16-1000-1.json, many-bf16-1000-2.json), commit 15c4f9df95a2, in 2 containers. 0 planned trials did not fit in the time.

| chats | mode | crashes | longest silence ms: median chat | worst chat of a crash, median (highest) | tokens/s, all chats | the same, prompts included | backup MB | GPU MB added |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | reread | 20 | 49 | 49 (54) | 35 | 35 | - | 56 |
| 1 | backup | 20 | 60 | 60 (69) | 34 | 34 | 13 | 56 |
| 4 | reread | 20 | 111 | 111 (133) | 133 | 130 | - | 202 |
| 4 | backup | 20 | 63 | 63 (132) | 122 | 115 | 52 | 176 |
| 8 | reread | 20 | 232 | 232 (246) | 262 | 240 | - | 362 |
| 8 | backup | 20 | 79 | 79 (95) | 239 | 215 | 104 | 428 |
| 16 | reread | 20 | 511 | 511 (556) | 519 | 422 | - | 956 |
| 16 | backup | 20 | 117 | 117 (144) | 482 | 383 | 208 | 914 |

| chats | mode | prompt tokens | first new token after ms, median (min-max) | detect | ready to read or write | first new token | longest silence, median (max) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | reread | 1,000 | 48 (44-54) | 1 | 5 | 41 | 49 (54) |
| 1 | backup | 1,000 | 60 (55-69) | 1 | 9 | 48 | 60 (69) |
| 4 | reread | 1,000 | 111 (106-133) | 2 | 9 | 99 | 111 (133) |
| 4 | backup | 1,000 | 63 (56-132) | 2 | 21 | 40 | 63 (132) |
| 8 | reread | 1,000 | 232 (226-246) | 1 | 14 | 217 | 232 (246) |
| 8 | backup | 1,000 | 79 (74-95) | 3 | 31 | 47 | 79 (95) |
| 16 | reread | 1,000 | 511 (498-556) | 1 | 19 | 489 | 511 (556) |
| 16 | backup | 1,000 | 117 (106-144) | 1 | 53 | 65 | 117 (144) |

### 0.5B, bf16, one L4, 4,000 tokens each

2 runs (many-bf16-4000-1.json, many-bf16-4000-2.json), commit 15c4f9df95a2, in 2 containers. 0 planned trials did not fit in the time.

| chats | mode | crashes | longest silence ms: median chat | worst chat of a crash, median (highest) | tokens/s, all chats | the same, prompts included | backup MB | GPU MB added |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | reread | 20 | 113 | 113 (122) | 35 | 34 | - | 216 |
| 1 | backup | 20 | 63 | 63 (77) | 35 | 33 | 50 | 264 |
| 4 | reread | 20 | 536 | 536 (614) | 134 | 107 | - | 942 |
| 4 | backup | 20 | 84 | 85 (140) | 123 | 99 | 200 | 780 |
| 8 | reread | 20 | 1104 | 1104 (1129) | 265 | 173 | - | 1840 |
| 8 | backup | 20 | 131 | 131 (271) | 240 | 157 | 399 | 1668 |
| 16 | reread | 20 | 1669 | 2289 (2331) | 498 | 242 | - | 2314 |
| 16 | backup | 20 | 308 | 375 (417) | 479 | 227 | 798 | 2128 |

| chats | mode | prompt tokens | first new token after ms, median (min-max) | detect | ready to read or write | first new token | longest silence, median (max) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | reread | 4,000 | 113 (107-122) | 1 | 3 | 107 | 113 (122) |
| 1 | backup | 4,000 | 63 (60-77) | 1 | 13 | 48 | 63 (77) |
| 4 | reread | 4,000 | 536 (511-614) | 1 | 12 | 525 | 536 (614) |
| 4 | backup | 4,000 | 84 (76-140) | 3 | 36 | 49 | 84 (140) |
| 8 | reread | 4,000 | 1104 (1043-1129) | 1 | 21 | 1083 | 1104 (1129) |
| 8 | backup | 4,000 | 131 (117-271) | 1 | 64 | 67 | 131 (271) |
| 16 | reread | 4,000 | 1668 (1052-2331) | 1 | 616 | 1088 | 1669 (2331) |
| 16 | backup | 4,000 | 261 (119-417) | 1 | 193 | 66 | 308 (417) |

### Changed replies

| run | compared | mode | replies | changed | gap between the two best logits there |
|---|---|---|---:|---:|---:|
| 0.5B, fp32, one L4, 250, 1,000 and 4,000 tokens mixed | written with others, against alone | reread | 30 | 0 | - |
| 0.5B, fp32, one L4, 250, 1,000 and 4,000 tokens mixed | written with others, against alone | backup | 30 | 0 | - |
| 0.5B, fp32, one L4, 250, 1,000 and 4,000 tokens mixed | written with others twice, no crash | reread | 150 | 0 | - |
| 0.5B, fp32, one L4, 250, 1,000 and 4,000 tokens mixed | written with others twice, no crash | backup | 150 | 0 | - |
| 0.5B, fp32, one L4, 250, 1,000 and 4,000 tokens mixed | crash, against no crash | reread | 300 | 0 | - |
| 0.5B, fp32, one L4, 250, 1,000 and 4,000 tokens mixed | crash, against no crash | backup | 300 | 0 | - |
| 0.5B, fp32, one L4, 1,000 tokens each | written with others, against alone | reread | 58 | 0 | - |
| 0.5B, fp32, one L4, 1,000 tokens each | written with others, against alone | backup | 58 | 0 | - |
| 0.5B, fp32, one L4, 1,000 tokens each | written with others twice, no crash | reread | 290 | 0 | - |
| 0.5B, fp32, one L4, 1,000 tokens each | written with others twice, no crash | backup | 290 | 0 | - |
| 0.5B, fp32, one L4, 1,000 tokens each | crash, against no crash | reread | 580 | 0 | - |
| 0.5B, fp32, one L4, 1,000 tokens each | crash, against no crash | backup | 580 | 0 | - |
| 0.5B, fp32, one L4, 4,000 tokens each | written with others, against alone | reread | 58 | 0 | - |
| 0.5B, fp32, one L4, 4,000 tokens each | written with others, against alone | backup | 58 | 0 | - |
| 0.5B, fp32, one L4, 4,000 tokens each | written with others twice, no crash | reread | 290 | 0 | - |
| 0.5B, fp32, one L4, 4,000 tokens each | written with others twice, no crash | backup | 290 | 0 | - |
| 0.5B, fp32, one L4, 4,000 tokens each | crash, against no crash | reread | 580 | 0 | - |
| 0.5B, fp32, one L4, 4,000 tokens each | crash, against no crash | backup | 580 | 0 | - |
| 0.5B, bf16, one L4, 250, 1,000 and 4,000 tokens mixed | written with others, against alone | reread | 30 | 9 | 0 to 0.25 |
| 0.5B, bf16, one L4, 250, 1,000 and 4,000 tokens mixed | written with others, against alone | backup | 30 | 9 | 0 to 0.25 |
| 0.5B, bf16, one L4, 250, 1,000 and 4,000 tokens mixed | written with others twice, no crash | reread | 150 | 0 | - |
| 0.5B, bf16, one L4, 250, 1,000 and 4,000 tokens mixed | written with others twice, no crash | backup | 150 | 0 | - |
| 0.5B, bf16, one L4, 250, 1,000 and 4,000 tokens mixed | crash, against no crash | reread | 300 | 80 | 0 to 0.25 |
| 0.5B, bf16, one L4, 250, 1,000 and 4,000 tokens mixed | crash, against no crash | backup | 300 | 0 | - |
| 0.5B, bf16, one L4, 1,000 tokens each | written with others, against alone | reread | 58 | 19 | 0 to 0.125 |
| 0.5B, bf16, one L4, 1,000 tokens each | written with others, against alone | backup | 58 | 21 | 0 to 0.125 |
| 0.5B, bf16, one L4, 1,000 tokens each | written with others twice, no crash | reread | 290 | 47 | 0 to 0.125 |
| 0.5B, bf16, one L4, 1,000 tokens each | written with others twice, no crash | backup | 290 | 0 | - |
| 0.5B, bf16, one L4, 1,000 tokens each | crash, against no crash | reread | 580 | 218 | 0 to 0.25 |
| 0.5B, bf16, one L4, 1,000 tokens each | crash, against no crash | backup | 580 | 0 | - |
| 0.5B, bf16, one L4, 4,000 tokens each | written with others, against alone | reread | 58 | 19 | 0 to 0.25 |
| 0.5B, bf16, one L4, 4,000 tokens each | written with others, against alone | backup | 58 | 19 | 0 to 0.25 |
| 0.5B, bf16, one L4, 4,000 tokens each | written with others twice, no crash | reread | 290 | 62 | 0 to 0.125 |
| 0.5B, bf16, one L4, 4,000 tokens each | written with others twice, no crash | backup | 290 | 0 | - |
| 0.5B, bf16, one L4, 4,000 tokens each | crash, against no crash | reread | 580 | 139 | 0 to 0.125 |
| 0.5B, bf16, one L4, 4,000 tokens each | crash, against no crash | backup | 580 | 0 | - |
