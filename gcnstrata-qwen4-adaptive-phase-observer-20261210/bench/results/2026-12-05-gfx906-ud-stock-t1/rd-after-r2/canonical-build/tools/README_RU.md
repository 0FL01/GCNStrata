# HC R2 canonical CPU build и release tooling — draft

Этот каталог содержит inspectable scripts. Он не выбирает будущий commit и не подставляет незавершённый root proof. Сейчас доступны только prepare_source_hc_v5.py --check-inputs и host проверки; source archive появится исключительно после явного опубликованного commit и полного HC proof.

Три identity разделены: canonical source/build donor ef72/de30; текущий selected rollback T1R1 9b506394/404b; HC candidate v5/322c. I15 не является автоматическим recovery target. selected_r1.py перед/после CPU build и перед подготовкой/выкладкой проверяет exact deployed2292, qualification/config/compose, все5 frozen R1 tools, sole strata-api, authenticated idle API, actual procELF/PID/env/args и healthy container. Смена выбранного production приведёт к отказу; latest не подхватывается.

## После root review и опубликованного commit

1. NC: python3 -B prepare_source_hc_v5.py --commit <published40> --root-proof <absolute completed root JSON> --root-proof-sha256 <SHA256>. Read-only ls-remote проверяет actual origin/main; local origin/main должен совпасть. Worktree bytes не используются. Сохраняются все canonical paths/modes/sizes/hashes, committed attributes и git blob identity. Разрешены только3 pinned runtime paths, прежние goal/docs и существующий curated prefix.
2. Source-inputs receipt даёт exact archive/tool SHA и remote paths. Root отдельно stage/run CPU builder после recovery текущего lease, под прежним nonblocking gpu.lock. Контейнер network none,4CPU/10GiB,noGPU devices; recipe I15 unchanged. All9 archives строго проверяются у I15 donor, isolatedv5 и canonical output: PF5cf…, остальные8 I15. Реальный N4 object1918… проверяется на всех3buildtrees. Source read-only parity и production before/after должны совпасть. Failed preflight создаёт только новый diagnostic builddir, не source/delta.
3. Source preparer выдаёт отдельный production-tools archive. Root: prepare_release_hc.py --commit ... --proof ... --proof-sha256 ... --build-receipt ... --build-receipt-sha256 ... --tools-manifest-sha256 ... --release-date <YYYYMMDD>. Это immutable R2 release/config/compose, без selection. Старый R1 assets/profile/aliases/server/frontend/sampling/reserves остаются; env delta ровно3 HC flags1. Default в runtime OFF.
4. Отдельный root-reviewed promote_hc.py сохраняет R1 rollback compose, ждёт idle/STOP/drain/KFD, выбирает R2 и проверяет actual HC4owner preparation, exact native/Python identity/authenticated smoke. При неудаче восстанавливает T1R1. Это действие сейчас не выполнялось.

root-proof-contract.json описывает точные поля HC proof; настоящего proof здесь нет. Shadow/cleanABBA/state и completed HTTP root analysis ebbfb86e pinned. HCclean strict FAIL20asyncwork differences остаётся исходным FAIL, scoped logical replay хранится отдельно. P1 нового profile — отдельная numerical policy; исходный combined FAIL сохраняется и не становится HC rollback/selection.

Размер 32 MiB ограничивает flat source-packet members, а curated Git blobs входят в source.diff с bound 256 MiB. Для canonical longPP receipts.tar.gz закреплены exact path, SHA256 и 42,337,035 bytes; preparer проверяет их на explicit published commit. Actual packet sizes проверяются до создания output directory; никакого общего увеличения лимитов нет.

Никакие GPU/MI50/HTTP/build/commit/push/production операции preparer draft не запускает. Родитель лично проверяет diff и host receipt до canonical freeze/launch.
