import{at as e,it as t,n,ot as r,tt as i,yt as a}from"./chunks/framework.Dv6LW42v.js";var o=JSON.parse(`{"title":"Metropolis–Hastings","description":"","frontmatter":{},"headers":[],"relativePath":"samplers/metropolis.md","filePath":"samplers/metropolis.md","lastUpdated":0}`),s={name:`samplers/metropolis.md`},c={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},l={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`1.975ex`,height:`2.265ex`,role:`img`,focusable:`false`,viewBox:`0 -751.2 873.1 1001.2`},u={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`3.411ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 1507.8 1000`},d={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`4.333ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 1915.2 1000`},f={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},p={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`4.716ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 2084.7 1000`},m={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`13.856ex`,height:`2.265ex`,role:`img`,focusable:`false`,viewBox:`0 -751.2 6124.5 1001.2`},h={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`6.869ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 3036.2 1000`},g={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},_={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`3.726ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 1647 1000`},v={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`1.76ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 778 1000`},y={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`7.459ex`,height:`2.488ex`,role:`img`,focusable:`false`,viewBox:`0 -849.5 3296.8 1099.5`},b={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},x={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`7.543ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 3334 1000`},S={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`1.749ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 773 1000`},C={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`8.045ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 3556 1000`},w=n(s,[[`render`,function(n,o,s,w,T,E){return a(),t(`div`,null,[o[37]||=i(`h1`,{id:`Metropolis–Hastings`,tabindex:`-1`},[r(`Metropolis–Hastings `),i(`a`,{class:`header-anchor`,href:`#Metropolis–Hastings`,"aria-label":`Permalink to “Metropolis–Hastings”`},`​`)],-1),i(`p`,null,[o[10]||=r(`A symmetric random walk proposes `,-1),i(`mjx-container`,c,[(a(),t(`svg`,l,[...o[0]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="q&#39;=q+s\\xi"><g data-mml-node="msup"><g data-mml-node="mi" data-latex="q"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mo" transform="translate(535.3,363) scale(0.707)" data-latex="&#39;"><path data-c="2032" d="M284 549C259 549 242 539 233 518L65 96L110 96L332 463C337 472 340 482 340 493C340 523 314 549 284 549Z"></path></g></g></g></g>`,1)]])),o[3]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,u,[...o[1]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="q&#39;=q+s\\xi"><g data-mml-node="mo" data-latex="="><path data-c="3D" d="M698 367L80 367C64 367 56 359 56 344C56 329 64 321 80 321L698 321C714 321 722 329 722 344C722 356 711 367 698 367M698 179L80 179C64 179 56 171 56 156C56 141 64 133 80 133L698 133C714 133 722 141 722 156C722 169 711 179 698 179Z"></path></g><g data-mml-node="mi" data-latex="q" transform="translate(1055.8,0)"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g></g></g>`,1)]])),o[4]||=i(`mjx-break`,{size:`3`},`\xA0`,-1),(a(),t(`svg`,d,[...o[2]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="q&#39;=q+s\\xi"><g data-mml-node="mo" data-latex="+"><path data-c="2B" d="M698 274L413 274L413 559C413 575 405 583 389 583C373 583 365 575 365 559L365 274L80 274C64 274 56 266 56 250C56 234 64 226 80 226L365 226L365-59C365-75 373-83 389-83C405-83 413-75 413-59L413 226L698 226C714 226 722 234 722 250C722 263 711 274 698 274Z"></path></g><g data-mml-node="mi" data-latex="s" transform="translate(1000.2,0)"><path data-c="1D460" d="M420 354C420 411 362 442 300 442C237 442 192 423 165 385C142 352 130 322 130 295C130 242 165 208 234 193C263 188 285 181 302 173C323 164 333 147 333 123C333 105 325 85 308 62C287 33 250 18 197 18C143 18 108 33 92 62C124 61 151 87 151 119C151 144 138 157 111 157C75 157 52 124 52 88C52 22 124-11 196-11C271-11 325 11 357 56C384 93 397 126 397 156C397 199 376 231 335 252C304 263 280 270 265 273C230 282 194 285 194 328C194 381 244 413 300 413C342 413 369 400 382 375C360 371 337 352 337 327C337 306 348 295 371 295C402 295 420 323 420 354Z"></path></g><g data-mml-node="mi" data-latex="\\xi" transform="translate(1469.2,0)"><path data-c="1D709" d="M101 420C101 375 121 340 161 315C69 244 23 174 23 105C23 70 40 42 52 24C69 7 86-6 105-16C154-37 226-64 286-88C307-98 318-101 318-127C318-152 299-175 274-175C246-175 218-165 190-144C185-141 180-139 177-139C168-139 163-144 163-153C163-158 169-165 180-174C207-195 238-205 274-205C331-205 380-152 380-95C380-58 364-34 331-21L271 2C242 13 222 20 211 25L152 48C105 67 81 96 81 133C81 200 149 271 198 297C222 289 251 285 284 285C347 285 379 296 379 319C379 340 351 350 295 350C265 350 238 346 214 339C196 358 187 382 187 412C187 485 239 549 291 575C304 561 325 554 355 554C416 554 446 566 446 589C446 610 418 620 361 620C338 620 318 618 301 615C299 624 298 633 298 643C298 652 300 665 303 680C303 691 298 697 287 697C272 697 265 679 265 644C265 637 267 626 271 609C190 584 101 516 101 420M362 590C376 590 389 589 400 587C388 585 373 584 356 584C343 584 333 585 326 588C335 589 347 590 362 590M294 320C309 320 323 319 334 318C323 315 307 314 287 314C274 314 262 315 253 318C265 319 279 320 294 320Z"></path></g></g></g>`,1)]]))]),o[11]||=r(`. The change in log density gives `,-1),i(`mjx-container`,f,[(a(),t(`svg`,p,[...o[5]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\log\\alpha=\\min(0,\\ell(q&#39;)-\\ell(q))"><g data-mml-node="mi" data-latex="\\log"><path data-c="6C" d="M144 3L255 0L255 39C219 39 197 40 190 44C183 48 180 60 180 79L180 694L33 683L33 645C68 645 90 642 97 636C104 630 108 616 108 593L108 79C108 60 105 48 98 44C91 40 69 39 33 39L33 0Z"></path><path data-c="6F" d="M249-11C311-11 363 11 406 55C449 99 471 152 471 214C471 277 450 332 408 378C366 424 313 448 250 448C187 448 135 424 92 378C49 332 28 277 28 214C28 152 49 99 92 55C135 11 188-11 249-11M250 21C202 21 166 42 141 85C125 113 117 159 117 222C117 283 125 327 140 355C164 398 200 419 249 419C296 419 332 398 357 357C374 329 382 284 382 222C382 106 348 21 250 21Z" transform="translate(278,0)"></path><path data-c="67" d="M431 453C393 453 358 438 326 408C296 431 262 442 223 442C137 442 59 378 59 294C59 252 74 218 104 192C85 168 75 141 75 110C75 72 88 43 113 24C71 10 28-26 28-77C28-120 56-154 111-178C153-197 199-206 249-206C300-206 347-197 389-178C444-154 471-120 471-75C471-22 449 17 405 42C359 67 308 70 234 70C190 70 166 70 161 71C133 75 113 102 113 133C113 148 117 162 126 174C154 155 186 145 223 145C309 145 386 209 386 293C386 332 373 364 347 389C372 412 399 423 428 423C423 418 420 410 420 400C420 378 431 367 453 367C474 367 485 378 485 401C485 432 461 453 431 453M223 411C277 411 304 372 304 294C304 215 277 175 223 175C168 175 141 214 141 293C141 372 168 411 223 411M164 4L222 4C274 4 316 1 348-6C391-15 412-39 412-77C412-109 392-134 352-153C321-168 287-175 250-175C214-175 180-168 148-153C107-134 87-109 87-77C87-35 123 4 164 4Z" transform="translate(778,0)"></path></g><g data-mml-node="mo" transform="translate(1278,0)"><path data-c="2061" d=""></path></g><g data-mml-node="mi" data-latex="\\alpha" transform="translate(1444.7,0)"><path data-c="1D6FC" d="M310 442C241 442 179 412 124 353C69 294 41 229 41 159C41 61 107-11 205-11C274-11 342 16 410 69C425 16 456-11 502-11C538-11 589 27 589 63C589 72 584 76 573 76C566 76 560 72 557 64C549 43 528 18 505 18C488 18 479 50 479 115C479 129 482 140 488 147C515 180 539 218 558 260C583 314 598 354 602 380L602 384C599 391 593 394 586 394C581 393 575 385 568 371C547 299 518 237 479 186L479 236C479 352 421 442 310 442M403 211C403 152 404 116 405 103C340 46 274 18 207 18C150 18 122 53 122 122C122 180 155 288 178 324C216 383 260 413 309 413C340 413 361 401 374 377C381 365 386 353 391 342C399 319 403 258 403 211Z"></path></g></g></g>`,1)]])),o[8]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,m,[...o[6]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\log\\alpha=\\min(0,\\ell(q&#39;)-\\ell(q))"><g data-mml-node="mo" data-latex="="><path data-c="3D" d="M698 367L80 367C64 367 56 359 56 344C56 329 64 321 80 321L698 321C714 321 722 329 722 344C722 356 711 367 698 367M698 179L80 179C64 179 56 171 56 156C56 141 64 133 80 133L698 133C714 133 722 141 722 156C722 169 711 179 698 179Z"></path></g><g data-mml-node="mo" data-latex="\\min" transform="translate(1055.8,0)"><path data-c="6D" d="M315 413C361 413 384 378 384 307L384 79C384 60 381 48 374 44C367 40 344 38 307 38L307 0L423 3L538 0L538 38C501 38 479 40 472 44C465 48 461 60 461 79L461 259C461 339 513 413 590 413C637 413 660 378 660 307L660 79C660 60 656 48 649 44C642 40 619 38 582 38L582 0L698 3L813 0L813 38C781 38 760 39 750 42C740 45 736 52 736 64L736 251C736 298 734 331 731 350C721 411 676 442 597 442C534 442 487 413 455 354C441 413 397 442 322 442C259 442 211 412 179 352L179 442L32 431L32 393C68 393 90 390 98 384C106 378 109 365 109 342L109 79C109 60 105 48 98 44C91 40 69 38 32 38L32 0L148 3L263 0L263 38C226 38 203 40 196 44C189 48 185 60 185 79L185 259C185 340 238 413 315 413Z"></path><path data-c="69" d="M194 601C194 631 169 657 139 657C109 657 83 631 83 601C83 571 108 544 138 544C169 544 194 570 194 601M143 3L247 0L247 39C214 39 194 41 188 45C182 49 180 60 180 78L180 445L37 433L37 395C70 395 91 392 98 387C105 382 108 368 108 345L108 79C108 60 105 48 98 44C91 40 69 39 33 39L33 0Z" transform="translate(833,0)"></path><path data-c="6E" d="M314 413C359 413 382 378 382 307L382 79C382 60 379 48 372 44C365 40 343 38 306 38L306 0L421 3L535 0L535 38C503 38 482 39 472 42C462 45 458 52 458 64L458 251C458 298 457 331 454 350C444 411 399 442 320 442C257 442 210 412 179 352L179 442L32 431L32 393C68 393 90 390 98 384C106 378 109 365 109 342L109 79C109 60 105 48 98 44C91 40 69 38 32 38L32 0L147 3L261 0L261 38C224 38 203 40 196 44C189 48 185 60 185 79L185 259C185 340 236 413 314 413Z" transform="translate(1111,0)"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(2722.8,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="mn" data-latex="0" transform="translate(3111.8,0)"><path data-c="30" d="M249-22C390-22 460 92 460 320C460 473 428 575 365 625C330 652 291 666 250 666C109 666 39 551 39 320C39 136 88-22 249-22M361 524C368 489 371 425 371 332C371 240 367 172 360 128C347 48 310 8 249 8C226 8 203 17 182 34C155 57 139 104 132 176C129 201 128 253 128 332C128 419 131 480 136 513C145 568 163 603 191 618C213 630 232 636 249 636C314 636 350 583 361 524Z"></path></g><g data-mml-node="mo" data-latex="," transform="translate(3611.8,0)"><path data-c="2C" d="M139 106C107 106 86 82 86 50C86 20 109-5 139-5C153-5 165-1 174 8L175 0C175-63 154-117 112-160C105-168 101-174 101-178C101-188 105-193 114-193C123-193 135-181 152-158C186-110 203-57 203 0C203 53 185 106 139 106Z"></path></g><g data-mml-node="mi" data-latex="\\ell" transform="translate(4056.4,0)"><path data-c="2113" d="M317 392C371 473 398 551 398 624C398 678 377 705 336 705C297 705 260 676 223 617C200 580 182 547 169 517C117 398 91 284 91 176L17 104C13 99 11 95 11 92C11 81 16 75 27 75C31 75 53 95 94 135C108 37 146-12 207-12C244-12 289 11 341 58C357 72 365 82 365 88C365 99 360 104 349 104C346 104 341 101 334 94C282 43 240 18 209 18C172 18 153 59 153 142C153 202 152 195 178 221C227 270 274 327 317 392M337 675C357 675 367 659 367 628C367 521 300 396 165 252C179 331 229 515 262 585C291 645 316 675 337 675Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(4473.4,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="msup" transform="translate(4862.4,0)"><g data-mml-node="mi" data-latex="q"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mo" transform="translate(535.3,363) scale(0.707)" data-latex="&#39;"><path data-c="2032" d="M284 549C259 549 242 539 233 518L65 96L110 96L332 463C337 472 340 482 340 493C340 523 314 549 284 549Z"></path></g></g><g data-mml-node="mo" data-latex=")" transform="translate(5735.5,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g></g></g>`,1)]])),o[9]||=i(`mjx-break`,{size:`3`},`\xA0`,-1),(a(),t(`svg`,h,[...o[7]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\log\\alpha=\\min(0,\\ell(q&#39;)-\\ell(q))"><g data-mml-node="mo" data-latex="-"><path data-c="2212" d="M698 270L80 270C64 270 56 263 56 250C56 237 64 230 80 230L698 230C714 230 722 237 722 250C722 262 710 270 698 270Z"></path></g><g data-mml-node="mi" data-latex="\\ell" transform="translate(1000.2,0)"><path data-c="2113" d="M317 392C371 473 398 551 398 624C398 678 377 705 336 705C297 705 260 676 223 617C200 580 182 547 169 517C117 398 91 284 91 176L17 104C13 99 11 95 11 92C11 81 16 75 27 75C31 75 53 95 94 135C108 37 146-12 207-12C244-12 289 11 341 58C357 72 365 82 365 88C365 99 360 104 349 104C346 104 341 101 334 94C282 43 240 18 209 18C172 18 153 59 153 142C153 202 152 195 178 221C227 270 274 327 317 392M337 675C357 675 367 659 367 628C367 521 300 396 165 252C179 331 229 515 262 585C291 645 316 675 337 675Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(1417.2,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="mi" data-latex="q" transform="translate(1806.2,0)"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mo" data-latex=")" transform="translate(2258.2,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g><g data-mml-node="mo" data-latex=")" transform="translate(2647.2,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g></g></g>`,1)]]))]),o[12]||=r(`.`,-1)]),o[38]||=e(`<h2 id="From-proposal-to-acceptance" tabindex="-1">From proposal to acceptance <a class="header-anchor" href="#From-proposal-to-acceptance" aria-label="Permalink to “From proposal to acceptance”">​</a></h2><p>Add scaled noise to the current position and evaluate the log density at the proposal. The log Hastings correction is zero for this symmetric proposal. Clamp the log ratio at zero, then compare it with the log of the uniform draw. An accepted proposal <code>y</code> is copied to the chain&#39;s point <code>x</code>, with its log density.</p><div class="backend-comparison" data-backend-comparison data-comparison-title="Evaluate and accept a random-walk proposal"><div data-backend-pane="source" data-label="Authored method"><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> random_walk</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x, noise, scale, control) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    y </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> x </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> scale </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> noise</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    log_hastings </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(scale)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> metropolis!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x; rng </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> nothing</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, scale, propose, in_support,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        noise </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> randn</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng, </span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position)), uniform </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> rand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng)) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    start </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> _from_usable_start</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity, x</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    y </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> copy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    y</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position, log_hastings </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> propose</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position, noise, scale, x</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">control)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    accepted, log_acceptance </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> false</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(scale, </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Inf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    if</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> in_support</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(y</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position, y</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">control)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        log_ratio </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> y</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> start </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_hastings</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        log_acceptance </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> _proposal_log_acceptance</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_ratio, y</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        accepted </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(uniform) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_acceptance</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    accepted </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;&amp;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> copy!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x, y)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> accepted, log_acceptance</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><details class="kernel-full-source"><summary>Complete Metropolis–Hastings method and constructor</summary><a href="/ReactiveKernelMethods.jl/dev/files/src/metropolis.jl" download="metropolis.jl">Download metropolis.jl</a><pre tabindex="0" aria-label="metropolis.jl"><code>@kernel density_point(position, control, density) = begin
    logdensity = density(position, control)
end

# A proposal returns y and log q(x | y) - log q(y | x).
@kernel random_walk(x, noise, scale, control) = begin
    y = x .+ scale .* noise
    log_hastings = zero(scale)
end
@kernel everywhere(x, control) = begin
    supported = true
end

# y = propose(x, noise) with noise ~ N(0, I), and a Metropolis-Hastings test. A caller
# that supplies \`noise\` and \`uniform\` repeats a step and needs no stream \`rng\`.
@kernel metropolis!(x; rng = nothing, scale, propose, in_support,
        noise = randn(rng, length(x.position)), uniform = rand(rng)) = begin
    start = _from_usable_start(x.logdensity, x.logdensity)
    y = copy(x)
    y.position, log_hastings = propose(x.position, noise, scale, x.control)
    accepted, log_acceptance = false, oftype(scale, -Inf)
    if in_support(y.position, y.control)
        log_ratio = y.logdensity - start + log_hastings
        log_acceptance = _proposal_log_acceptance(log_ratio, y.logdensity)
        accepted = log(uniform) &lt; log_acceptance
    end
    accepted &amp;&amp; copy!(x, y)
    return accepted, log_acceptance
end

&quot;&quot;&quot;
    metropolis_hastings(logdensity; position, noise, uniform, rng, scale=1, control=(),
                        proposal=nothing, in_support=nothing, cached_logdensity=nothing)

Construct a random-walk Metropolis step. Omit both variates to draw fresh
standard-normal noise and an independent uniform for each Julia step.
Supply both to replay a step, or pass an RNG to \`transition!(prepared, rng)\`.
With a stream, \`rng = random_stream(key)\`, the step draws both inside its
method, and every target computes the draws from the same key by the same
definition ([\`random_stream\`](@ref) says how far they agree). The result then
also holds \`rng\`, the stream after the step&#39;s draws. A \`Float32\` position
takes the stream&#39;s normal numbers rounded to \`Float32\`.
A general \`proposal(position, noise, scale,
control)\` returns the proposed position and \`log q(old | new) - log q(new | old)\`.
The optional \`in_support(candidate, control)\` guards evaluation of the proposed
density. A supplied initial log density is reusable on rejection.

A proposal whose log density is NaN or \`Inf\` is refused, and so is a start
there, with an \`ArgumentError\`: the chain would never leave it. A start at
\`-Inf\` is left with the first proposal whose log density is finite.

For JAX batches with a partial target, \`jax.lax.map\` over the single-chain
transition preserves the support guard for each lane.

Functions take ordinary Julia values. Bind the JAX counterparts by the names
\`logdensity\`, \`proposal\` and \`in_support\` when emitting a Julia callable.
Existing \`PureKernel\` and \`BlackBoxKernel\` values keep their own bindings.
&quot;&quot;&quot;
Base.@nospecializeinfer function metropolis_hastings(@nospecialize(logdensity);
        position::AbstractVector{T}, noise=nothing, uniform=nothing, rng=nothing,
        scale=one(eltype(position)), control=(), @nospecialize(proposal=nothing), @nospecialize(in_support=nothing),
        cached_logdensity=nothing) where {T&lt;:Union{Float32,Float64}}
    inside = !isnothing(rng)
    draws, random_inputs = inside ? _stream_variates(position, rng, :noise, noise, uniform) :
        _initial_variates(position, :noise, noise, uniform)
    step = T(scale)
    isfinite(step) &amp;&amp; step &gt;= 0 || throw(ArgumentError(&quot;proposal scale must be finite and nonnegative&quot;))
    q = Vector{T}(position)
    entry = (; position=q, draws..., scale=step, control)
    if !isnothing(cached_logdensity)
        entry = (; entry..., logdensity=T(cached_logdensity))
        _check_start(&quot;\`cached_logdensity\`&quot;, entry.logdensity)
    end
    bindings = (; density=_sampler_binding(:logdensity, logdensity),
        propose=_sampler_binding(:proposal, something(proposal, random_walk)),
        in_support=_sampler_binding(:in_support, something(in_support, everywhere)))
    outputs = (:position, :logdensity, :accepted, :log_acceptance)
    # A step that draws inside also returns its stream after the draws.
    inside &amp;&amp; (outputs = (outputs..., :rng))
    _standard_transition(density_point, metropolis!, entry, outputs, bindings, nothing;
        hints=(; logdensity=zero(T), propose=(q, zero(T))), random_inputs,
        draw=inside ? _stream_key : _noise_draw(T))
end
</code></pre></details></div><div data-backend-pane="julia" data-label="Generated Julia"><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">y_position </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (y_position_buffer .</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> position </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> scale </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> noise)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">log_hastings </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(scale)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">accepted </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> false</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">log_acceptance </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(scale, </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Inf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">y_logdensity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> _julia_store!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">nothing</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, ws</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">kernels</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">logdensity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(y_position, control))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">log_ratio </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (y_logdensity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> start) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_hastings</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">log_acceptance </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">isnan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_ratio) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (y_logdensity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(y_logdensity, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Inf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_ratio, </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Inf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">min</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_ratio), log_ratio))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">accepted </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(uniform) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_acceptance</span></span></code></pre></div><details class="kernel-full-source"><summary>Complete generated Julia transition</summary><a href="/ReactiveKernelMethods.jl/dev/files/generated/samplers/julia/metropolis.jl" download="metropolis.jl">Download metropolis.jl</a><pre tabindex="0" aria-label="metropolis.jl"><code>((ws, out, oracle, args)-&gt;begin
        local y_position_buffer = ws.banks.y_position_buffer
        local position_buffer = out[1]
        position = args[1]
        noise = args[2]
        uniform = args[3]
        scale = args[4]
        control = args[5]
        logdensity = args[6]
        start = _julia_store!(nothing, _from_usable_start(logdensity, logdensity))
        y_position = (y_position_buffer .= position .+ scale .* noise)
        log_hastings = zero(scale)
        accepted = false
        log_acceptance = oftype(scale, -Inf)
        y_logdensity = _julia_store!(nothing, ws.kernels.logdensity(y_position, control))
        log_ratio = (y_logdensity - start) + log_hastings
        log_acceptance = ifelse(isnan(log_ratio) | (y_logdensity == oftype(y_logdensity, Inf)), oftype(log_ratio, -Inf), min(zero(log_ratio), log_ratio))
        accepted = log(uniform) &lt; log_acceptance
        if accepted
            (position, logdensity) = (_julia_store!(position_buffer, y_position), y_logdensity)
        end
        return _julia_outputs!(ws.outputs, out, (position, logdensity, accepted, log_acceptance))
    end)
</code></pre></details></div><div data-backend-pane="jax" data-label="Generated JAX"><div class="language-python" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">python</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray(position)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">noise_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray(noise)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">y_position </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> position_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> scale </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> noise_array</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">log_hastings </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray(jnp.zeros_like(scale), </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">dtype</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">jnp.float64)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">accepted </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">False</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">dtype</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">jnp.bool_)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">log_acceptance </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray(</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">jnp.inf, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">dtype</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">jnp.float64)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">y_logdensity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> _returned(callbacks.logdensity(y_position, control), </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;logdensity&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, (</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;y_logdensity&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, jnp.float64))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">log_ratio </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray(y_logdensity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> start </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_hastings, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">dtype</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">jnp.float64)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">log_acceptance </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> _kernel_log_acceptance(log_ratio, y_logdensity)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">accepted </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> _kernel_accepted(uniform, log_acceptance)</span></span></code></pre></div><details class="kernel-full-source"><summary>Complete generated JAX module</summary><a href="/ReactiveKernelMethods.jl/dev/files/generated/samplers/jax/metropolis.py" download="metropolis.py">Download metropolis.py</a><pre tabindex="0" aria-label="metropolis.py"><code># Generated by ReactiveKernelMethods. Do not edit.
from __future__ import annotations
from types import SimpleNamespace
from collections import namedtuple

BINDINGS = (&quot;logdensity&quot;,)

def _check_bindings(names):
    unknown = sorted(set(names).difference(BINDINGS))
    if unknown:
        takes = &quot;, &quot;.join(map(repr, BINDINGS)) if BINDINGS else &quot;nothing: what it calls is inside it&quot;
        raise TypeError(&quot;bind() got &quot; + &quot;, &quot;.join(map(repr, unknown))
                        + &quot;, which this module does not take. It takes &quot; + takes)

def bind(**bindings):
    _check_bindings(bindings)
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    INPUTS = (&quot;position&quot;, &quot;noise&quot;, &quot;uniform&quot;, &quot;scale&quot;, &quot;control&quot;, &quot;logdensity&quot;,)
    OUTPUTS = (&quot;position&quot;, &quot;logdensity&quot;, &quot;accepted&quot;, &quot;log_acceptance&quot;,)

    def transition(position, noise, uniform, scale, control, logdensity):
        if jnp.ndim(position) != 1 or jnp.shape(noise) != jnp.shape(position):
            raise ValueError(&#39;noise must be a vector matching position&#39;)
        start = _kernel_start(logdensity, logdensity)
        position_array = jnp.asarray(position)
        noise_array = jnp.asarray(noise)
        y_position = position_array + scale * noise_array
        log_hastings = jnp.asarray(jnp.zeros_like(scale), dtype=jnp.float64)
        accepted = jnp.asarray(False, dtype=jnp.bool_)
        log_acceptance = jnp.asarray(-jnp.inf, dtype=jnp.float64)
        y_logdensity = _returned(callbacks.logdensity(y_position, control), &quot;logdensity&quot;, (&quot;y_logdensity&quot;, jnp.float64))
        log_ratio = jnp.asarray(y_logdensity - start + log_hastings, dtype=jnp.float64)
        log_acceptance = _kernel_log_acceptance(log_ratio, y_logdensity)
        accepted = _kernel_accepted(uniform, log_acceptance)
        def when_accepted():
            (position_2, logdensity_2) = (y_position, y_logdensity)
            return (position_2, logdensity_2)
        def unless_accepted():
            return (position, logdensity)
        (position, logdensity) = jax.lax.cond(_boolean(accepted), when_accepted, unless_accepted)
        return (position, logdensity, accepted, log_acceptance)

    def _returned(value, function, held):
        # A number that a function returns has the type of its prototype. A plain Python number, and a weakly typed
        # value of the same kind, count as that type. A random key and an array are no numbers.
        if isinstance(held, list):
            if isinstance(value, (tuple, list, dict)) and len(value) == len(held):
                for i, (key, child) in enumerate(held):
                    _returned(value[key] if isinstance(value, dict) else value[i], function, child)
        elif held is not None and value is not None and jnp.ndim(value) == 0:
            place, expected = held
            expected, found = jax.dtypes.canonicalize_dtype(expected), jnp.result_type(value)
            if jnp.issubdtype(found, jax.dtypes.prng_key):
                return value
            kinds = [{&#39;u&#39;: &#39;i&#39;}.get(getattr(d, &#39;kind&#39;, None), getattr(d, &#39;kind&#39;, None)) for d in (expected, found)]
            weak = isinstance(value, (bool, int, float)) or getattr(value, &#39;weak_type&#39;, False)
            if found != expected and not (weak and kinds[0] == kinds[1]):
                raise TypeError(f&#39;\`{function}\` returned a number of type {found} for \`{place}\`, and the prototype of &#39;
                                f&#39;\`{place}\` is of type {expected}. A number that a method makes has the type of its &#39;
                                f&#39;prototype. Convert the result: jnp.asarray(value, dtype=jnp.{expected})&#39;)
        return value

    def _outputs(value, n):
        if not isinstance(value, tuple) or len(value) != n:
            raise ValueError(f&#39;kernel must return a tuple of {n} outputs&#39;)
        return value

    def _record_input(value, fields):
        if fields is None:
            return value
        return tuple(_record_input(value[key] if isinstance(value, dict) else value[i], child)
                     for i, (key, child) in enumerate(fields))

    def _scalar_like(value, previous):
        if jnp.isscalar(previous):
            dtype = jnp.result_type(previous)
            previous_kind = getattr(dtype, &#39;kind&#39;, None)  # extended dtypes include PRNG keys
            kind = jnp.result_type(value).kind
            if previous_kind == kind or previous_kind in (&#39;i&#39;, &#39;u&#39;) and kind in (&#39;i&#39;, &#39;u&#39;):
                return jnp.asarray(value, dtype=dtype)
        return jnp.asarray(value)

    def _boolean(value):
        value = jnp.asarray(value)
        if value.shape != () or value.dtype != jnp.bool_:
            raise ValueError(&#39;condition must be a scalar boolean&#39;)
        return value

    def _repeat_count(value):
        value = jnp.asarray(value)
        message = &#39;repeat count must be a nonnegative scalar integer&#39;
        if value.shape == () and value.dtype == jnp.bool_:
            return value.astype(jnp.int32)  # Julia Bool is an Integer
        if value.shape != () or not jnp.issubdtype(value.dtype, jnp.integer):
            raise ValueError(message)
        if isinstance(value, jax.core.Tracer):
            checkify.debug_check(value &gt;= 0, message)
        elif value &lt; 0:
            raise ValueError(message)
        return value

    jax.config.update(&quot;jax_enable_x64&quot;, True)

    callbacks = SimpleNamespace()
    def _build_kernel_start():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        import numpy as np
        import scipy.special as ssp
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _rk_check(valid: ArrayLike, message: str) -&gt; None:
            # ReactiveKernels._runtime_check: raises when the program runs on values
            # that fail the check.
            def check(v):
                import numpy as np
                if not np.all(v):
                    raise ValueError(message)
            # A plate checks all active lanes together. Re-entering checked
            # batches outer vmap axes too; an empty axis executes no checks.
            @jax.custom_batching.custom_vmap
            def checked(v):
                # Keep a successful check on the device, including inside scans.
                jax.lax.cond(jnp.all(v), lambda: None, lambda: jax.debug.callback(check, v))
                return ()
            @checked.def_vmap
            def checked_batch(axis_size, in_batched, v):
                if axis_size:
                    # The lanes&#39; flags are stored first. Without the barrier the GPU
                    # compiler puts what computes them into the reducing kernel.
                    checked(jnp.all(jax.lax.optimization_barrier(v)))
                return (), ()
            # Indexed reads may batch this call: every lane shares its failure guard.
            checked_batch._rk_checks_all_lanes = True
            checked(valid)


        def _from_usable_start(value: ArrayLike, logdensity: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`_from_usable_start\` from its authored source.&quot;&quot;&quot;
            def else_arm():
                _rk_check(logdensity &lt; jnp.inf, &quot;the log density at \`position\` is NaN or Inf, and a chain never leaves such a start; give another \`position\`&quot;)
                return None
            branch = jax.lax.cond(logdensity &lt; jnp.inf, lambda: None, else_arm)
            return value


        def kernel(logdensity: ArrayLike, input_logdensity: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`start\` from the inputs.&quot;&quot;&quot;
            from_usable_start = _from_usable_start(logdensity, input_logdensity)
            start = from_usable_start
            return jnp.asarray(start, dtype=jnp.float64)

        return kernel

    _kernel_start = _build_kernel_start()

    def default_logdensity(*args):
        raise ValueError(&quot;supply the JAX callback \\U00000022logdensity\\U00000022 to module.bind(...)&quot;)
    callbacks.logdensity = bindings.get(&quot;logdensity&quot;, default_logdensity)

    def _build_kernel_log_acceptance():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _proposal_log_acceptance(log_ratio: ArrayLike, logdensity: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`_proposal_log_acceptance\` from its authored source.&quot;&quot;&quot;
            return jnp.where(jnp.isnan(log_ratio) | (logdensity == jnp.inf), -jnp.inf, jnp.minimum(jnp.zeros_like(log_ratio), log_ratio))


        def kernel(log_ratio: ArrayLike, logdensity: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`log_acceptance\` from the inputs.&quot;&quot;&quot;
            proposal_log_acceptance = _proposal_log_acceptance(log_ratio, logdensity)
            log_acceptance = proposal_log_acceptance
            return jnp.asarray(log_acceptance, dtype=jnp.float64)

        return kernel

    _kernel_log_acceptance = _build_kernel_log_acceptance()

    def _build_kernel_accepted():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        import numpy as np
        import scipy.special as ssp
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _rk_check(valid: ArrayLike, message: str) -&gt; None:
            # ReactiveKernels._runtime_check: raises when the program runs on values
            # that fail the check.
            def check(v):
                import numpy as np
                if not np.all(v):
                    raise ValueError(message)
            # A plate checks all active lanes together. Re-entering checked
            # batches outer vmap axes too; an empty axis executes no checks.
            @jax.custom_batching.custom_vmap
            def checked(v):
                # Keep a successful check on the device, including inside scans.
                jax.lax.cond(jnp.all(v), lambda: None, lambda: jax.debug.callback(check, v))
                return ()
            @checked.def_vmap
            def checked_batch(axis_size, in_batched, v):
                if axis_size:
                    # The lanes&#39; flags are stored first. Without the barrier the GPU
                    # compiler puts what computes them into the reducing kernel.
                    checked(jnp.all(jax.lax.optimization_barrier(v)))
                return (), ()
            # Indexed reads may batch this call: every lane shares its failure guard.
            checked_batch._rk_checks_all_lanes = True
            checked(valid)


        def kernel(uniform: ArrayLike, log_acceptance: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`accepted\` from the inputs.&quot;&quot;&quot;
            _rk_check(jnp.all(jnp.logical_not(uniform &lt; 0)), &quot;DomainError: log of a negative real value&quot;)
            accepted = jnp.log(uniform) &lt; log_acceptance
            return jnp.asarray(accepted, dtype=jnp.bool_)

        return kernel

    _kernel_accepted = _build_kernel_accepted()


    return SimpleNamespace(transition=transition, INPUTS=INPUTS, OUTPUTS=OUTPUTS)

_default = bind()
transition = _default.transition
INPUTS = _default.INPUTS
OUTPUTS = _default.OUTPUTS
</code></pre></details></div></div><p>The rule is one function for every sampler with an acceptance test. A proposal whose log density is NaN or <code>Inf</code> is refused:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@traceable</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> _proposal_log_acceptance</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_ratio, logdensity) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">isnan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_ratio) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (logdensity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(logdensity, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Inf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_ratio, </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Inf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">),</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        min</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_ratio), log_ratio))</span></span></code></pre></div><p>A chain never leaves a start whose own log density is NaN or <code>Inf</code>, so <code>_from_usable_start</code> refuses such a start with an <code>ArgumentError</code>. A start at <code>-Inf</code> is left with the first proposal whose log density is finite.</p><p>The noise and the uniform number are arguments of the method with their draw as the default. Supply both to repeat a step, or pass a stream, <code>rng = random_stream(key)</code>, and the method draws them (<a href="./../draws">Random draws</a>).</p><p>The constructor selects the random-walk equations when you omit <code>proposal</code>. For an asymmetric proposal, supply a function returning both the candidate and the log Hastings correction. An optional <code>in_support</code> guards evaluation of the candidate density, so a model can reject an out-of-domain point before calling its target.</p><h2 id="A-two-dimensional-proposal" tabindex="-1">A two-dimensional proposal <a class="header-anchor" href="#A-two-dimensional-proposal" aria-label="Permalink to “A two-dimensional proposal”">​</a></h2>`,9),i(`p`,null,[o[18]||=r(`For `,-1),i(`mjx-container`,g,[(a(),t(`svg`,_,[...o[13]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\ell(q)=-q^\\mathsf{T}q/2"><g data-mml-node="mi" data-latex="\\ell"><path data-c="2113" d="M317 392C371 473 398 551 398 624C398 678 377 705 336 705C297 705 260 676 223 617C200 580 182 547 169 517C117 398 91 284 91 176L17 104C13 99 11 95 11 92C11 81 16 75 27 75C31 75 53 95 94 135C108 37 146-12 207-12C244-12 289 11 341 58C357 72 365 82 365 88C365 99 360 104 349 104C346 104 341 101 334 94C282 43 240 18 209 18C172 18 153 59 153 142C153 202 152 195 178 221C227 270 274 327 317 392M337 675C357 675 367 659 367 628C367 521 300 396 165 252C179 331 229 515 262 585C291 645 316 675 337 675Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(417,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="mi" data-latex="q" transform="translate(806,0)"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mo" data-latex=")" transform="translate(1258,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g></g></g>`,1)]])),o[16]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,v,[...o[14]||=[i(`g`,{stroke:`currentColor`,fill:`currentColor`,"stroke-width":`0`,transform:`scale(1,-1)`},[i(`g`,{"data-mml-node":`math`,"data-latex":`\\ell(q)=-q^\\mathsf{T}q/2`},[i(`g`,{"data-mml-node":`mo`,"data-latex":`=`},[i(`path`,{"data-c":`3D`,d:`M698 367L80 367C64 367 56 359 56 344C56 329 64 321 80 321L698 321C714 321 722 329 722 344C722 356 711 367 698 367M698 179L80 179C64 179 56 171 56 156C56 141 64 133 80 133L698 133C714 133 722 141 722 156C722 169 711 179 698 179Z`})])])],-1)]])),o[17]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,y,[...o[15]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\ell(q)=-q^\\mathsf{T}q/2"><g data-mml-node="mo" data-latex="-"><path data-c="2212" d="M698 270L80 270C64 270 56 263 56 250C56 237 64 230 80 230L698 230C714 230 722 237 722 250C722 262 710 270 698 270Z"></path></g><g data-mml-node="msup" data-latex="q^\\mathsf{T}" transform="translate(778,0)"><g data-mml-node="mi" data-latex="q"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="TeXAtom" transform="translate(535.3,363) scale(0.707)" data-latex="\\mathsf{T}" data-mjx-texclass="ORD"><g data-mml-node="mi" data-latex="T"><path data-c="1D5B3" d="M644 616L644 688L36 688L36 616L190 616C198 617 204 617 208 617L293 617L293 0L388 0L388 617L472 617C476 617 482 617 490 616Z"></path></g></g></g><g data-mml-node="mi" data-latex="q" transform="translate(1844.8,0)"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mo" data-latex="/" transform="translate(2296.8,0)"><path data-c="2F" d="M444 718C445 720 445 723 445 726C445 742 437 750 421 750C410 750 403 745 399 734L57-218C56-220 56-223 56-226C56-242 64-250 80-250C91-250 98-245 102-234Z"></path></g><g data-mml-node="mn" data-latex="2" transform="translate(2796.8,0)"><path data-c="32" d="M237 666C186 666 143 648 106 612C69 576 50 534 50 483C50 449 75 424 106 424C136 424 161 450 161 480C161 513 137 536 105 536C102 536 100 536 98 535C117 584 161 627 224 627C306 627 352 556 352 470C352 403 318 331 250 255L62 43C49 28 50 29 50 0L421 0L450 180L417 180C409 129 402 100 396 91C391 86 361 84 306 84L139 84L236 179C304 243 390 312 419 365C439 400 449 435 449 470C449 588 357 666 237 666Z"></path></g></g></g>`,1)]]))]),o[19]||=r(`, start at `,-1),o[20]||=i(`code`,null,`[0.25, -0.5]`,-1),o[21]||=r(` with cached log density `,-1),o[22]||=i(`code`,null,`-0.15625`,-1),o[23]||=r(`. Supply noise `,-1),o[24]||=i(`code`,null,`[0.5, 0.375]`,-1),o[25]||=r(`, scale `,-1),o[26]||=i(`code`,null,`1`,-1),o[27]||=r(`, and uniform `,-1),o[28]||=i(`code`,null,`0.2`,-1),o[29]||=r(`.`,-1)]),o[39]||=e(`<table tabindex="0"><thead><tr><th>Quantity</th><th>Julia and JAX</th></tr></thead><tbody><tr><td>Returned position</td><td><code>[0.75, -0.125]</code></td></tr><tr><td>Log density there</td><td><code>-0.2890625</code></td></tr><tr><td>Log acceptance probability</td><td><code>-0.1328125</code></td></tr><tr><td>Accepted</td><td><code>true</code></td></tr></tbody></table>`,1),i(`p`,null,[o[35]||=r(`Since `,-1),i(`mjx-container`,b,[(a(),t(`svg`,x,[...o[30]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\log(0.2)\\approx-1.6094"><g data-mml-node="mi" data-latex="\\log"><path data-c="6C" d="M144 3L255 0L255 39C219 39 197 40 190 44C183 48 180 60 180 79L180 694L33 683L33 645C68 645 90 642 97 636C104 630 108 616 108 593L108 79C108 60 105 48 98 44C91 40 69 39 33 39L33 0Z"></path><path data-c="6F" d="M249-11C311-11 363 11 406 55C449 99 471 152 471 214C471 277 450 332 408 378C366 424 313 448 250 448C187 448 135 424 92 378C49 332 28 277 28 214C28 152 49 99 92 55C135 11 188-11 249-11M250 21C202 21 166 42 141 85C125 113 117 159 117 222C117 283 125 327 140 355C164 398 200 419 249 419C296 419 332 398 357 357C374 329 382 284 382 222C382 106 348 21 250 21Z" transform="translate(278,0)"></path><path data-c="67" d="M431 453C393 453 358 438 326 408C296 431 262 442 223 442C137 442 59 378 59 294C59 252 74 218 104 192C85 168 75 141 75 110C75 72 88 43 113 24C71 10 28-26 28-77C28-120 56-154 111-178C153-197 199-206 249-206C300-206 347-197 389-178C444-154 471-120 471-75C471-22 449 17 405 42C359 67 308 70 234 70C190 70 166 70 161 71C133 75 113 102 113 133C113 148 117 162 126 174C154 155 186 145 223 145C309 145 386 209 386 293C386 332 373 364 347 389C372 412 399 423 428 423C423 418 420 410 420 400C420 378 431 367 453 367C474 367 485 378 485 401C485 432 461 453 431 453M223 411C277 411 304 372 304 294C304 215 277 175 223 175C168 175 141 214 141 293C141 372 168 411 223 411M164 4L222 4C274 4 316 1 348-6C391-15 412-39 412-77C412-109 392-134 352-153C321-168 287-175 250-175C214-175 180-168 148-153C107-134 87-109 87-77C87-35 123 4 164 4Z" transform="translate(778,0)"></path></g><g data-mml-node="mo" transform="translate(1278,0)"><path data-c="2061" d=""></path></g><g data-mml-node="mo" data-latex="(" transform="translate(1278,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="mn" data-latex="0.2" transform="translate(1667,0)"><path data-c="30" d="M249-22C390-22 460 92 460 320C460 473 428 575 365 625C330 652 291 666 250 666C109 666 39 551 39 320C39 136 88-22 249-22M361 524C368 489 371 425 371 332C371 240 367 172 360 128C347 48 310 8 249 8C226 8 203 17 182 34C155 57 139 104 132 176C129 201 128 253 128 332C128 419 131 480 136 513C145 568 163 603 191 618C213 630 232 636 249 636C314 636 350 583 361 524Z"></path><path data-c="2E" d="M192 53C192 82 168 106 139 106C110 106 86 82 86 53C86 24 110 0 139 0C168 0 192 24 192 53Z" transform="translate(500,0)"></path><path data-c="32" d="M237 666C186 666 143 648 106 612C69 576 50 534 50 483C50 449 75 424 106 424C136 424 161 450 161 480C161 513 137 536 105 536C102 536 100 536 98 535C117 584 161 627 224 627C306 627 352 556 352 470C352 403 318 331 250 255L62 43C49 28 50 29 50 0L421 0L450 180L417 180C409 129 402 100 396 91C391 86 361 84 306 84L139 84L236 179C304 243 390 312 419 365C439 400 449 435 449 470C449 588 357 666 237 666Z" transform="translate(778,0)"></path></g><g data-mml-node="mo" data-latex=")" transform="translate(2945,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g></g></g>`,1)]])),o[33]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,S,[...o[31]||=[i(`g`,{stroke:`currentColor`,fill:`currentColor`,"stroke-width":`0`,transform:`scale(1,-1)`},[i(`g`,{"data-mml-node":`math`,"data-latex":`\\log(0.2)\\approx-1.6094`},[i(`g`,{"data-mml-node":`mo`,"data-latex":`\\approx`},[i(`path`,{"data-c":`2248`,d:`M717 432L717 434C717 445 712 450 701 450C694 450 689 446 686 439C679 404 665 377 645 360C612 331 577 317 539 317C510 317 480 328 449 349C392 390 358 413 347 420C304 445 266 457 232 457C125 457 77 382 56 284L56 281C56 271 61 266 72 266C81 266 86 270 88 278C95 313 108 339 128 356C161 385 196 399 235 399C264 399 293 388 324 366C381 326 415 303 426 296C469 271 507 259 541 259C648 259 696 334 717 432M717 216L717 219C717 229 712 234 701 234C694 234 689 230 686 223C679 188 665 162 645 144C612 115 577 101 539 101C510 101 480 112 449 134C392 174 358 197 347 204C304 229 266 241 232 241C125 241 77 166 56 68L56 66C56 55 61 50 72 50C81 50 86 54 88 62C95 97 108 123 128 140C161 169 196 183 235 183C264 183 293 172 324 151C381 110 415 87 426 80C469 55 507 43 541 43C648 43 696 118 717 216Z`})])])],-1)]])),o[34]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,C,[...o[32]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\log(0.2)\\approx-1.6094"><g data-mml-node="mo" data-latex="-"><path data-c="2212" d="M698 270L80 270C64 270 56 263 56 250C56 237 64 230 80 230L698 230C714 230 722 237 722 250C722 262 710 270 698 270Z"></path></g><g data-mml-node="mn" data-latex="1.6094" transform="translate(778,0)"><path data-c="31" d="M269 666C228 624 168 603 89 603L89 564C141 564 184 572 217 588L217 82C217 64 213 52 204 47C195 42 170 39 130 39L95 39L95 0C120 2 174 3 257 3C340 3 394 2 419 0L419 39L384 39C343 39 318 42 310 47C302 52 297 64 297 82L297 636C297 660 295 666 269 666Z"></path><path data-c="2E" d="M192 53C192 82 168 106 139 106C110 106 86 82 86 53C86 24 110 0 139 0C168 0 192 24 192 53Z" transform="translate(500,0)"></path><path data-c="36" d="M383 504C416 504 432 521 432 555C432 627 378 666 304 666C221 666 155 627 106 548C63 480 42 403 42 316C42 189 65 100 112 47C152 1 198-22 251-22C312-22 362 1 401 47C438 91 457 144 457 205C457 266 439 318 403 361C365 407 316 431 257 431C205 431 165 402 138 346L138 352C138 465 166 561 226 605C252 624 279 633 306 633C342 633 368 623 385 602C351 602 334 583 334 553C334 525 355 504 383 504M344 340C355 317 361 272 361 206C361 141 356 98 345 76C325 35 294 14 251 14C222 14 200 24 184 44C171 60 162 74 158 85C146 116 140 163 140 227C140 255 144 282 151 308C164 355 201 399 256 399C295 399 325 379 344 340Z" transform="translate(778,0)"></path><path data-c="30" d="M249-22C390-22 460 92 460 320C460 473 428 575 365 625C330 652 291 666 250 666C109 666 39 551 39 320C39 136 88-22 249-22M361 524C368 489 371 425 371 332C371 240 367 172 360 128C347 48 310 8 249 8C226 8 203 17 182 34C155 57 139 104 132 176C129 201 128 253 128 332C128 419 131 480 136 513C145 568 163 603 191 618C213 630 232 636 249 636C314 636 350 583 361 524Z" transform="translate(1278,0)"></path><path data-c="39" d="M116 140C83 140 67 123 67 89C67 14 128-22 207-22C287-22 351 18 398 99C437 166 457 243 457 329C457 456 434 546 388 599C349 644 304 666 253 666C194 666 145 645 106 602C63 557 42 503 42 440C42 379 60 327 96 284C134 238 183 215 242 215C294 215 334 243 361 299L361 286C361 177 342 103 303 63C272 30 239 14 206 14C166 14 137 23 118 42C149 42 165 60 165 91C165 119 144 140 116 140M243 246C204 246 175 266 155 306C144 329 138 374 138 439C138 504 145 548 158 573C180 613 212 633 253 633C294 633 324 608 343 558C354 531 361 485 361 420C361 333 322 246 243 246Z" transform="translate(1778,0)"></path><path data-c="34" d="M353 677C344 677 336 672 330 663L28 199L28 163L289 163L289 81C289 63 285 51 278 46C271 41 252 39 219 39L194 39L194 0C223 2 269 3 331 3C393 3 439 2 468 0L468 39L443 39C410 39 391 41 384 46C377 51 373 63 373 81L373 163L471 163L471 202L373 202L373 660C373 670 366 677 353 677M295 553L295 202L67 202Z" transform="translate(2278,0)"></path></g></g></g>`,1)]]))]),o[36]||=r(` lies below the log acceptance probability, the proposal passes and the candidate becomes the returned position.`,-1)]),o[40]||=e(`<p>From the package checkout, run the Julia script with <code>julia --project=. examples/samplers/metropolis.jl</code>. The JAX script imports the tracked module from <code>generated/samplers/jax</code>.</p><details class="kernel-full-source"><summary>Julia example</summary><a href="/ReactiveKernelMethods.jl/dev/files/examples/samplers/metropolis.jl" download="metropolis.jl">Download metropolis.jl</a><pre tabindex="0" aria-label="metropolis.jl"><code>using ReactiveKernelMethods, LinearAlgebra

q = [0.25, -0.5]
draw = [0.5, 0.375]
joint(q, _) = (-dot(q, q) / 2, -q)
density(q, control) = first(joint(q, control))
sampler = metropolis_hastings(density; position=q, noise=draw, scale=1.0,
    uniform=0.2, cached_logdensity=density(q, ()))
native = prepare_julia(sampler)
result = transition!(native)
println(result)
</code></pre></details><details class="kernel-full-source"><summary>JAX example</summary><a href="/ReactiveKernelMethods.jl/dev/files/examples/samplers/metropolis.py" download="metropolis.py">Download metropolis.py</a><pre tabindex="0" aria-label="metropolis.py"><code>import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import emitted  # noqa: F401  (import path for the emitted modules)
import jax
import jax.numpy as jnp
import metropolis as module

q = jnp.array([0.25, -0.5], dtype=jnp.float64)
draw = jnp.array([0.5, 0.375], dtype=q.dtype)
def joint(q, control):
    return -jnp.dot(q, q) / 2, -q
value, gradient = joint(q, ())
bound = module.bind(logdensity=lambda q, c: joint(q, c)[0])
args = (q, draw, 0.2, 1.0, (), value)
out = dict(zip(bound.OUTPUTS, jax.jit(bound.transition)(*args)))
for name, result in out.items():
    print(name, result.tolist())
</code></pre></details>`,3)])}]]);export{o as __pageData,w as default};