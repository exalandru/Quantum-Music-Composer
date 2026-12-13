# Third-party notices

Quantum Music Composer is built on the open-source software and model weights listed below. Each entry gives the
name, the source, the exact version or commit this release was built from, and the licence. The licence texts that
require reproduction follow the tables.

The app itself is released under the Apache License 2.0 (`LICENSE`).

## 1. Software linked into the app

### Swift packages in `qmc-engine`

Pinned in `src/engine/Package.resolved`. The first three are the direct dependencies; the rest are their dependencies.

| Package | Source | Version (commit) | Licence |
|---|---|---|---|
| mlx-swift | https://github.com/ml-explore/mlx-swift | 0.33.0 (7ede4fd6d05f63305c1c0ebf4f8c1909a637c574) | MIT, Copyright (c) 2023 ml-explore |
| mlx-swift-lm | https://github.com/ml-explore/mlx-swift-lm | 3.33.0 (ca661dc6885f8603e911746838b60d312439a368) | MIT, Copyright (c) 2024 ml-explore |
| swift-transformers | https://github.com/huggingface/swift-transformers | 1.4.0 (402a8a1105f52038b0949d9596981fc9e32bed17) | Apache-2.0 |
| swift-huggingface | https://github.com/huggingface/swift-huggingface | 1.0.1 (84ced3d4fa31b1bc8c74f420d346f690cb6b0f35) | Apache-2.0 |
| swift-jinja | https://github.com/huggingface/swift-jinja | 3.2.1 (3104efda56131c37dda52e9142f02cc2425c02e6) | Apache-2.0, Copyright 2022 Hugging Face SAS. |
| EventSource | https://github.com/mattt/EventSource | 1.6.1 (c3c9534a38895f13a6fd929ea18619c97f889631) | MIT, Copyright 2025 Mattt (https://mat.tt) |
| swift-crypto | https://github.com/apple/swift-crypto | 4.5.2 (da9d28d69ebe3894b18376c8f2395c2f37b8448f) | Apache-2.0 |
| swift-asn1 | https://github.com/apple/swift-asn1 | 1.7.5 (97fd57437fc94cfa6b62f2b8f84c50f433534e17) | Apache-2.0 |
| swift-collections | https://github.com/apple/swift-collections | 1.7.6 (88754449ab766a739610b660e117762115fabc9c) | Apache-2.0 with Runtime Library Exception |
| swift-numerics | https://github.com/apple/swift-numerics | 1.1.1 (0c0290ff6b24942dadb83a929ffaaa1481df04a2) | Apache-2.0 with Runtime Library Exception |
| yyjson | https://github.com/ibireme/yyjson | 0.13.0 (6447536015f3d600f3d65323b10976103b337ca7) | MIT, Copyright (c) 2020 YaoYuan |

`swift-syntax` (603.0.2) is also pinned in `Package.resolved` for the build-time macros of mlx-swift-lm; it is not
linked into the app and nothing of it is shipped.

### Components vendored inside mlx-swift (`Source/Cmlx`)

| Component | Source | Version | Licence |
|---|---|---|---|
| MLX | https://github.com/ml-explore/mlx | v0.32.4 (36969c094354086e15d2a327a9c50feb20b9cf11) | MIT, Copyright (c) 2023 Apple Inc. |
| MLX-C | https://github.com/ml-explore/mlx-c | v0.8.0 (a26f2d584a14ec619ae8db9a09be03becd47598a) | MIT, Copyright (c) 2023 ml-explore |
| {fmt} | https://github.com/fmtlib/fmt | as vendored by mlx-swift 0.33.0 | MIT, Copyright (c) 2012 - present, Victor Zverovich and {fmt} contributors |
| JSON for Modern C++ | https://github.com/nlohmann/json | as vendored by mlx-swift 0.33.0 | MIT, Copyright (c) 2013-2022 Niels Lohmann |
| metal-cpp | https://developer.apple.com/metal/cpp/ | as vendored by mlx-swift 0.33.0 | Apache-2.0, Copyright (c) 2024 Apple Inc. |

## 2. Data shipped inside the app

| Resource | Source | Licence |
|---|---|---|
| `genres_vocab.txt` (genre vocabulary of the song planner, in `qmc-engine`) | `acestep/genres_vocab.txt` of https://github.com/ace-step/ACE-Step-1.5 | MIT, Copyright (c) 2026 ACEStep |

## 3. Model weights

The weights are not part of the app. They are distributed through the Quantum Suite model store: the app downloads the
files of the model you choose, at the pinned revisions of its manifest, from the Quantum Suite repositories on Hugging Face
(`quantum-suite/*-Quantum-MLX`, MLX-converted by QMC's converter from the upstream models listed) and does not convert
anything on your Mac. One file is fetched from its upstream repository instead, as published: the HeartMuLa tokenizer
(`tokenizer.json`) from HeartMuLa/HeartMuLaGen. Each model is used under its own licence, which you accept with the download where it asks for it. The licences are named as the app shows them (`Catalogue.swift`) and checked against the model cards.

| Model | Repository (pinned revision) | Licence |
|---|---|---|
| ACE-Step 1.5 XL (Turbo, SFT) with its planner and text encoder | ACE-Step/Ace-Step1.5 (19671f406d603126926c1b7e2adc169acbcade22), ACE-Step/acestep-5Hz-lm-4B (0a3ec94b557aea7d508da38b31cfe7341f6ff737), ACE-Step/acestep-v15-xl-turbo (d4a0b288b83ebb7e25a8c0b32c573c22e134e8ee), ACE-Step/acestep-v15-xl-sft (d06de46b4622f781cf07f4a013a67d591ca52819) | MIT, https://github.com/ace-step/ACE-Step-1.5/blob/main/LICENSE |
| Stable Audio 3 Medium | stabilityai/stable-audio-3-medium (d4d3579395a8ac0df4ab13b5b1d7138ce7290f81) | Stability AI Community License, https://huggingface.co/stabilityai/stable-audio-3-medium/blob/main/LICENSE.md. Its T5Gemma text encoder is also under the Gemma Terms of Use, https://ai.google.dev/gemma/terms |
| HeartMuLa 3B (happy-new-year) with HeartCodec | HeartMuLa/HeartMuLa-oss-3B-happy-new-year (41d4faafc5bde6990bf8505daa70840fb3c4a3e7), HeartMuLa/HeartCodec-oss-20260123 (58ec14fd02a123316e4fdaa9fe49fa7a902d1a6f), HeartMuLa/HeartMuLaGen (6f76e891c10ef8ae50fa6f2fb48fab783f3ce1d7) | Apache-2.0, https://huggingface.co/HeartMuLa/HeartMuLa-oss-3B-happy-new-year |
| MiniMax-Music3 (8, 6 and 4 bit) | quantum-suite/MiniMax-Music3-Quantum-MLX (model store `minimax-music3`), converted from MiniMaxAI/MiniMax-Music3 (1b525ccb685ae809f33027c51c351eeb5833cf72). Not an official MiniMax release; the repository states its changes | MiniMax-Music3 Community License, https://huggingface.co/MiniMaxAI/MiniMax-Music3/blob/main/LICENSE (Copyright (c) 2026 MiniMax). The model's language model was fine-tuned from Qwen3-8B (Apache-2.0, Copyright Alibaba Cloud), its diffusion transformer modified from stable-audio-tools (MIT, Copyright (c) 2023 Stability AI) and its decoder from the Descript Audio Codec (MIT, Copyright (c) 2023-present Descript) |
| Stylus 4B (8 bit), the prompt enhancer | quantum-suite/Stylus-4B-Quantum-MLX (model store `stylus-4b`, catalogue sequence 26), fine-tuned from google/gemma-4-E4B-it (4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) | Apache-2.0 as the model card of google/gemma-4-E4B-it states it, https://huggingface.co/google/gemma-4-E4B-it ; licence page https://ai.google.dev/gemma/docs/gemma_4_license |

The Stable Audio 3 repository carries this notice: "Gemma is provided under and subject to the Gemma Terms of Use
found at ai.google.dev/gemma/terms". Use of the MiniMax-Music3 and Stable Audio 3 models is subject to the
acceptable-use and commercial terms of their licences; read them before you rely on the output commercially.

MiniMax-Music3 Community License, in short (read the licence): the interface of a commercial product that uses the model must show
"MiniMax-Music3" (the app names the model so in the model picker, the composer and the Models sheet); above US$20 million of yearly
revenue from such products MiniMax's written authorisation is needed; use must follow the Acceptable Use Policy of the licence (no
infringement of third-party rights, no impersonation without consent, no military use, machine-generated content disclosed where made
public), which the composer reminds you of next to the description.

## 4. Licence texts

The MIT licence text is the same for every MIT-licensed component below except for the copyright line, which is given with each text.

### MIT: mlx-swift

Applies to: mlx-swift

    MIT License

    Copyright (c) 2023 ml-explore

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

### MIT: mlx-swift-lm

Applies to: mlx-swift-lm

    MIT License

    Copyright (c) 2024 ml-explore

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

### MIT: EventSource

Applies to: EventSource

    Copyright 2025 Mattt (https://mat.tt)

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the "Software"),
    to deal in the Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, sublicense,
    and/or sell copies of the Software, and to permit persons to whom the
    Software is furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in
    all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
    OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
    FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
    DEALINGS IN THE SOFTWARE.

### MIT: yyjson

Applies to: yyjson (Swift package, 0.13.0)

    MIT License

    Copyright (c) 2020 YaoYuan <ibireme@gmail.com>

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

### MIT: MLX

Applies to: MLX (vendored in mlx-swift)

    MIT License

    Copyright © 2023 Apple Inc.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

### MIT: MLX-C

Applies to: MLX-C (vendored in mlx-swift)

    MIT License

    Copyright (c) 2023 ml-explore

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

### MIT: {fmt}

Applies to: {fmt} (vendored in mlx-swift)

    Copyright (c) 2012 - present, Victor Zverovich and {fmt} contributors

    Permission is hereby granted, free of charge, to any person obtaining
    a copy of this software and associated documentation files (the
    "Software"), to deal in the Software without restriction, including
    without limitation the rights to use, copy, modify, merge, publish,
    distribute, sublicense, and/or sell copies of the Software, and to
    permit persons to whom the Software is furnished to do so, subject to
    the following conditions:

    The above copyright notice and this permission notice shall be
    included in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
    EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
    MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
    NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
    LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
    OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
    WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

    --- Optional exception to the license ---

    As an exception, if, as a result of your compiling your source code, portions
    of this Software are embedded into a machine-executable object form of such
    source code, you may redistribute such embedded portions in such object form
    without including the above copyright and permission notices.

### MIT: JSON for Modern C++

Applies to: nlohmann/json (vendored in mlx-swift)

    MIT License

    Copyright (c) 2013-2022 Niels Lohmann

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

### MIT: ACE-Step 1.5

Applies to: `genres_vocab.txt`, and the ACE-Step model weights (MIT per their model cards)

    MIT License

    Copyright (c) 2026 ACEStep

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

### MIT: stable-audio-tools and Descript Audio Codec (parts of the MiniMax-Music3 model)

Applies to: the diffusion transformer of MiniMax-Music3, modified from stable-audio-tools (Copyright (c) 2023 Stability AI), and its decoder, modified from the Descript Audio Codec (Copyright (c) 2023-present, Descript). The model's licence (MiniMax-Music3 Community License) states both. QMC's engine ports the model's architecture to MLX; the weights are the model's.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

### MiniMax-Music3 Community License

Applies to: the MiniMax-Music3 model (its weights, parameters, configuration files and inference code), which QMC downloads in a converted form (quantum-suite/MiniMax-Music3-Quantum-MLX) and runs with its own MLX port. The text below is the LICENSE file of MiniMaxAI/MiniMax-Music3 (revision 1b525ccb685ae809f33027c51c351eeb5833cf72), reproduced unchanged (SHA-256 b21d12df2adae59dad3fcf80c1d81492654c662342f497d9a9770198c9317e58).

```text
MiniMax-Music3 COMMUNITY LICENSE

Copyright (c) 2026 MiniMax

Permission is hereby granted, free of charge, to any person obtaining a copy of this Software,
including the model weights, parameters, configuration files, inference code and associated
documentation (the “Software”), to deal in the Software, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or provide copies of the Software,
and to permit persons to whom the Software is furnished to do so, subject to the following
conditions:

1. The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

2. Your use of the Software must comply with applicable laws and regulations (including
trade-compliance laws and regulations) and must comply with the Acceptable Use Policy in Exhibit A.
Especially, you must not violate any third party’s intellectual-property or other rights while using
the Software.

3. Commercial Terms

    1. You shall prominently display “MiniMax-Music3” on the user interface of commercial product or
    service that uses the Software.

    2. You shall obtain a separate, prior written authorization from MiniMax by contacting
    api@minimax.io with the subject line “MiniMax-Music3 licensing - authorization request”, if the
    aggregate yearly revenue generated from such products and services provided by you and/or any of
    your affiliates exceeds 20 million US dollars (or equivalent in other currencies).

4. If you provide or make available to any third party a product, service, or hosted service that
permits the generation of outputs using the Software, you must, before making that product or
service available and throughout its operation, implement, maintain, test, and periodically review
reasonable and proportionate technical and organizational safeguards designed to prevent and
mitigate access, uses, and outputs that violate this License, including uses or outputs that
infringe, misappropriate, or otherwise violate any third party’s intellectual-property or other
rights. You must not knowingly disable, materially weaken, or permit the circumvention of those
safeguards. You are responsible for implementing and enforcing these requirements with respect to
your products, services, systems, users, and downstream recipients.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES
OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE. YOU SHALL BE SOLELY
RESPONSIBLE FOR DETERMINING THE APPROPRIATENESS OF USING, REPRODUCING, MODIFYING, PERFORMING,
DISPLAYING OR DISTRIBUTING ANY OF THE SOFTWARE OR OUTPUTS AND ASSUME ANY AND ALL RISKS ASSOCIATED
WITH YOUR OR A THIRD PARTY’S USE OR DISTRIBUTION OF ANY OF THE SOFTWARE OR OUTPUTS AND YOUR EXERCISE
OF RIGHTS AND PERMISSIONS UNDER THIS LICENSE. YOU SHALL INDEMNIFY AND HOLD HARMLESS MINIMAX FROM AND
AGAINST ANY AND ALL LOSSES, LIABILITIES, DAMAGES, CLAIMS, COSTS, AND EXPENSES ARISING OUT OF OR
RELATING TO ANY OF YOUR BREACH OF THIS LICENSE.

Please note that MiniMax-Music3 was fine-tuned from Qwen3-8B (https://huggingface.co/Qwen/Qwen3-8B),
which is licensed under the Apache License 2.0
(https://huggingface.co/Qwen/Qwen3-8B/blob/main/LICENSE). DiT-2B was modified from the  Stable Audio
code (https://github.com/Stability-AI/stable-audio-tools), which is licensed under the MIT License
(https://github.com/Stability-AI/stable-audio-tools/blob/main/LICENSE). The VAE was modified from
the DAC code (https://github.com/descriptinc/descript-audio-codec), which is licensed under the MIT
License (https://github.com/descriptinc/descript-audio-codec/blob/main/LICENSE).

Exhibit A — Acceptable Use Policy

MiniMax reserves the right to update this Acceptable Use Policy from time to time.

Last revised: August [6], 2026.

MiniMax is committed to promoting the safe and responsible use of its tools and features. You agree
not to use the Software and in any of the following ways:

1. Use in any manner that violates any applicable national, federal, state, local, or international
law, regulation, or other legal requirement, or that infringes, misappropriates, or otherwise
violates any third party’s intellectual-property or other proprietary rights, including without
limitation, through unauthorized reproduction, distribution, public display, public performance, or
creation of derivative works;

2. Use in any manner that may harm yourself or others;

3. Use to generate, repurpose or distribute any content to harm yourself or others;

4. Use to circumvent or bypass any safety guardrails or safeguards we have implemented;

5. Use in any manner that exploits or harms, or intends to exploit or harm, minors;

6. Use to generate or disseminate verifiably false information and/or content for the purpose of
harming others or influencing elections;

7. Use to manufacture or facilitate false online engagement, including fake reviews and other means
of false online engagement;

8. Use to intentionally defame, disparage, or otherwise harass others;

9. Use to generate and/or disseminate malware (including ransomware) or any other content intended
to damage electronic systems;

10. Use to generate or disseminate personally identifiable information for the purpose of harming
others;

11. Use to generate or disseminate information (including images, code, posts, or articles) in or to
any public environment (including via bot tweets or similar means) without clearly and prominently
disclosing that such information and/or content is machine-generated;

12. Use to impersonate another person without that person’s consent, authorization, or lawful right
to do so;

13. Use to make high-risk automated decisions in critical domains that affect individual safety,
rights, or well-being (such as law enforcement, immigration, healthcare or medical services,
critical-infrastructure management, product-safety components, essential services, credit,
employment, housing, education, social scoring, or insurance);

14. Use in any manner that violates or disregards the social, ethical, or moral standards of other
countries or regions;

15. Use to carry out, assist, threaten, incite, plan, advocate for, or encourage violent extremism
or terrorism;

16. Use for any purpose intended to discriminate against, or harm, individuals or groups based on
protected characteristics or categories, online or offline social behavior, or known or predicted
personality traits;

17. Use to intentionally exploit the vulnerabilities of specific populations based on age, social,
physical, or psychological characteristics, so as to materially distort the behavior of a member of
that group in a manner that causes, or is likely to cause, physical or psychological harm to that
person or to others;

18. Use for military purposes; and

19. Use to engage in any unauthorized or unlicensed professional activity, including but not limited
to financial, legal, medical or healthcare, or other professional practice.
```

### Apache License 2.0

Applies to: swift-transformers, swift-huggingface, swift-jinja, swift-crypto, swift-asn1, swift-collections, swift-numerics, metal-cpp, and the Stylus 4B (Gemma 4 E4B base), HeartMuLa and MiniMax-Music3 (its Qwen3-8B language model) model weights. The text below is the licence file of swift-huggingface; the other packages ship the same text.
swift-collections and swift-numerics append the Runtime Library Exception, reproduced after it.

                                     Apache License
                               Version 2.0, January 2004
                            http://www.apache.org/licenses/

       TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

       1. Definitions.

          "License" shall mean the terms and conditions for use, reproduction,
          and distribution as defined by Sections 1 through 9 of this document.

          "Licensor" shall mean the copyright owner or entity authorized by
          the copyright owner that is granting the License.

          "Legal Entity" shall mean the union of the acting entity and all
          other entities that control, are controlled by, or are under common
          control with that entity. For the purposes of this definition,
          "control" means (i) the power, direct or indirect, to cause the
          direction or management of such entity, whether by contract or
          otherwise, or (ii) ownership of fifty percent (50%) or more of the
          outstanding shares, or (iii) beneficial ownership of such entity.

          "You" (or "Your") shall mean an individual or Legal Entity
          exercising permissions granted by this License.

          "Source" form shall mean the preferred form for making modifications,
          including but not limited to software source code, documentation
          source, and configuration files.

          "Object" form shall mean any form resulting from mechanical
          transformation or translation of a Source form, including but
          not limited to compiled object code, generated documentation,
          and conversions to other media types.

          "Work" shall mean the work of authorship, whether in Source or
          Object form, made available under the License, as indicated by a
          copyright notice that is included in or attached to the work
          (an example is provided in the Appendix below).

          "Derivative Works" shall mean any work, whether in Source or Object
          form, that is based on (or derived from) the Work and for which the
          editorial revisions, annotations, elaborations, or other modifications
          represent, as a whole, an original work of authorship. For the purposes
          of this License, Derivative Works shall not include works that remain
          separable from, or merely link (or bind by name) to the interfaces of,
          the Work and Derivative Works thereof.

          "Contribution" shall mean any work of authorship, including
          the original version of the Work and any modifications or additions
          to that Work or Derivative Works thereof, that is intentionally
          submitted to Licensor for inclusion in the Work by the copyright owner
          or by an individual or Legal Entity authorized to submit on behalf of
          the copyright owner. For the purposes of this definition, "submitted"
          means any form of electronic, verbal, or written communication sent
          to the Licensor or its representatives, including but not limited to
          communication on electronic mailing lists, source code control systems,
          and issue tracking systems that are managed by, or on behalf of, the
          Licensor for the purpose of discussing and improving the Work, but
          excluding communication that is conspicuously marked or otherwise
          designated in writing by the copyright owner as "Not a Contribution."

          "Contributor" shall mean Licensor and any individual or Legal Entity
          on behalf of whom a Contribution has been received by Licensor and
          subsequently incorporated within the Work.

       2. Grant of Copyright License. Subject to the terms and conditions of
          this License, each Contributor hereby grants to You a perpetual,
          worldwide, non-exclusive, no-charge, royalty-free, irrevocable
          copyright license to reproduce, prepare Derivative Works of,
          publicly display, publicly perform, sublicense, and distribute the
          Work and such Derivative Works in Source or Object form.

       3. Grant of Patent License. Subject to the terms and conditions of
          this License, each Contributor hereby grants to You a perpetual,
          worldwide, non-exclusive, no-charge, royalty-free, irrevocable
          (except as stated in this section) patent license to make, have made,
          use, offer to sell, sell, import, and otherwise transfer the Work,
          where such license applies only to those patent claims licensable
          by such Contributor that are necessarily infringed by their
          Contribution(s) alone or by combination of their Contribution(s)
          with the Work to which such Contribution(s) was submitted. If You
          institute patent litigation against any entity (including a
          cross-claim or counterclaim in a lawsuit) alleging that the Work
          or a Contribution incorporated within the Work constitutes direct
          or contributory patent infringement, then any patent licenses
          granted to You under this License for that Work shall terminate
          as of the date such litigation is filed.

       4. Redistribution. You may reproduce and distribute copies of the
          Work or Derivative Works thereof in any medium, with or without
          modifications, and in Source or Object form, provided that You
          meet the following conditions:

          (a) You must give any other recipients of the Work or
              Derivative Works a copy of this License; and

          (b) You must cause any modified files to carry prominent notices
              stating that You changed the files; and

          (c) You must retain, in the Source form of any Derivative Works
              that You distribute, all copyright, patent, trademark, and
              attribution notices from the Source form of the Work,
              excluding those notices that do not pertain to any part of
              the Derivative Works; and

          (d) If the Work includes a "NOTICE" text file as part of its
              distribution, then any Derivative Works that You distribute must
              include a readable copy of the attribution notices contained
              within such NOTICE file, excluding those notices that do not
              pertain to any part of the Derivative Works, in at least one
              of the following places: within a NOTICE text file distributed
              as part of the Derivative Works; within the Source form or
              documentation, if provided along with the Derivative Works; or,
              within a display generated by the Derivative Works, if and
              wherever such third-party notices normally appear. The contents
              of the NOTICE file are for informational purposes only and
              do not modify the License. You may add Your own attribution
              notices within Derivative Works that You distribute, alongside
              or as an addendum to the NOTICE text from the Work, provided
              that such additional attribution notices cannot be construed
              as modifying the License.

          You may add Your own copyright statement to Your modifications and
          may provide additional or different license terms and conditions
          for use, reproduction, or distribution of Your modifications, or
          for any such Derivative Works as a whole, provided Your use,
          reproduction, and distribution of the Work otherwise complies with
          the conditions stated in this License.

       5. Submission of Contributions. Unless You explicitly state otherwise,
          any Contribution intentionally submitted for inclusion in the Work
          by You to the Licensor shall be under the terms and conditions of
          this License, without any additional terms or conditions.
          Notwithstanding the above, nothing herein shall supersede or modify
          the terms of any separate license agreement you may have executed
          with Licensor regarding such Contributions.

       6. Trademarks. This License does not grant permission to use the trade
          names, trademarks, service marks, or product names of the Licensor,
          except as required for reasonable and customary use in describing the
          origin of the Work and reproducing the content of the NOTICE file.

       7. Disclaimer of Warranty. Unless required by applicable law or
          agreed to in writing, Licensor provides the Work (and each
          Contributor provides its Contributions) on an "AS IS" BASIS,
          WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
          implied, including, without limitation, any warranties or conditions
          of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
          PARTICULAR PURPOSE. You are solely responsible for determining the
          appropriateness of using or redistributing the Work and assume any
          risks associated with Your exercise of permissions under this License.

       8. Limitation of Liability. In no event and under no legal theory,
          whether in tort (including negligence), contract, or otherwise,
          unless required by applicable law (such as deliberate and grossly
          negligent acts) or agreed to in writing, shall any Contributor be
          liable to You for damages, including any direct, indirect, special,
          incidental, or consequential damages of any character arising as a
          result of this License or out of the use or inability to use the
          Work (including but not limited to damages for loss of goodwill,
          work stoppage, computer failure or malfunction, or any and all
          other commercial damages or losses), even if such Contributor
          has been advised of the possibility of such damages.

       9. Accepting Warranty or Additional Liability. While redistributing
          the Work or Derivative Works thereof, You may choose to offer,
          and charge a fee for, acceptance of support, warranty, indemnity,
          or other liability obligations and/or rights consistent with this
          License. However, in accepting such obligations, You may act only
          on Your own behalf and on Your sole responsibility, not on behalf
          of any other Contributor, and only if You agree to indemnify,
          defend, and hold each Contributor harmless for any liability
          incurred by, or claims asserted against, such Contributor by reason
          of your accepting any such warranty or additional liability.

       END OF TERMS AND CONDITIONS

       APPENDIX: How to apply the Apache License to your work.

          To apply the Apache License to your work, attach the following
          boilerplate notice, with the fields enclosed by brackets "[]"
          replaced with your own identifying information. (Don't include
          the brackets!)  The text should be enclosed in the appropriate
          comment syntax for the file format. We also recommend that a
          file or class name and description of purpose be included on the
          same "printed page" as the copyright notice for easier
          identification within third-party archives.

       Copyright 2025 Hugging Face SAS.

       Licensed under the Apache License, Version 2.0 (the "License");
       you may not use this file except in compliance with the License.
       You may obtain a copy of the License at

           http://www.apache.org/licenses/LICENSE-2.0

       Unless required by applicable law or agreed to in writing, software
       distributed under the License is distributed on an "AS IS" BASIS,
       WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
       See the License for the specific language governing permissions and
       limitations under the License.

### Runtime Library Exception to the Apache License 2.0

As it appears in the licence files of swift-collections and swift-numerics:

    ## Runtime Library Exception to the Apache 2.0 License: ##


        As an exception, if you use this Software to compile your source code and
        portions of this Software are embedded into the binary product as a result,
        you may redistribute such product without providing attribution as would
        otherwise be required by Sections 4(a), 4(b) and 4(d) of the License.

### NOTICE file of swift-asn1

                                The SwiftASN1 Project
                                =====================

    Please visit the SwiftASN1 web site for more information:

      * https://github.com/apple/swift-asn1

    Copyright 2022 The SwiftASN1 Project

    The SwiftASN1 Project licenses this file to you under the Apache License,
    version 2.0 (the "License"); you may not use this file except in compliance
    with the License. You may obtain a copy of the License at:

      https://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
    License for the specific language governing permissions and limitations
    under the License.

    Also, please refer to each LICENSE.txt file, which is located in
    the 'license' directory of the distribution file, for the license terms of the
    components that this product depends on.

    ---

    This product contains derivations of various scripts from SwiftNIO.

      * LICENSE (Apache License 2.0):
        * https://www.apache.org/licenses/LICENSE-2.0
      * HOMEPAGE:
        * https://github.com/apple/swift-nio

    ---

    This product contains derivations of various scripts from Swift OpenAPI Generator.

      * LICENSE (Apache License 2.0):
        * https://www.apache.org/licenses/LICENSE-2.0
      * HOMEPAGE:
        * https://github.com/apple/swift-openapi-generator

### NOTICE file of swift-crypto

                                The SwiftCrypto Project
                                =======================

    Please visit the SwiftCrypto web site for more information:

      * https://github.com/apple/swift-crypto

    Copyright 2019 The SwiftCrypto Project

    The SwiftCrypto Project licenses this file to you under the Apache License,
    version 2.0 (the "License"); you may not use this file except in compliance
    with the License. You may obtain a copy of the License at:

      https://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
    License for the specific language governing permissions and limitations
    under the License.

    Also, please refer to each LICENSE.<component>.txt file, which is located in
    the 'license' directory of the distribution file, for the license terms of the
    components that this product depends on.

    -------------------------------------------------------------------------------

    This product contains test vectors from Google's wycheproof project.

      * LICENSE (Apache License 2.0):
        * https://github.com/C2SP/wycheproof/blob/31387e2cd596587c859c611027b6a44d2e2b65ff/LICENSE
      * HOMEPAGE:
        * https://github.com/google/wycheproof

    ---

    This product contains a derivation of various files from SwiftNIO.

      * LICENSE (Apache License 2.0):
        * https://www.apache.org/licenses/LICENSE-2.0
      * HOMEPAGE:
        * https://github.com/apple/swift-nio
