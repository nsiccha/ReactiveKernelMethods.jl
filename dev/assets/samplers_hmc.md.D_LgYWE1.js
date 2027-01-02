import{at as e,it as t,n,ot as r,tt as i,yt as a}from"./chunks/framework.Dv6LW42v.js";var o=JSON.parse(`{"title":"Euclidean Hamiltonian Monte Carlo","description":"","frontmatter":{},"headers":[],"relativePath":"samplers/hmc.md","filePath":"samplers/hmc.md","lastUpdated":0}`),s={name:`samplers/hmc.md`},c={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},l={style:{"vertical-align":`0`},xmlns:`http://www.w3.org/2000/svg`,width:`2.362ex`,height:`1.545ex`,role:`img`,focusable:`false`,viewBox:`0 -683 1044 683`},u={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},d={style:{"vertical-align":`-0.561ex`},xmlns:`http://www.w3.org/2000/svg`,width:`3.726ex`,height:`2.253ex`,role:`img`,focusable:`false`,viewBox:`0 -748 1647 996`},f={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},p={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`6.92ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 3058.7 1000`},m={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`1.76ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 778 1000`},h={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`5.486ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 2425 1000`},g={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`12.794ex`,height:`2.488ex`,role:`img`,focusable:`false`,viewBox:`0 -849.5 5655.1 1099.5`},_={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},v={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`1.138ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 503 1000`},y={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`10.63ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 4698.4 1000`},b={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},x={style:{"vertical-align":`-0.464ex`},xmlns:`http://www.w3.org/2000/svg`,width:`6.08ex`,height:`2.485ex`,role:`img`,focusable:`false`,viewBox:`0 -893.3 2687.4 1098.3`},S={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},C={style:{"vertical-align":`-0.464ex`},xmlns:`http://www.w3.org/2000/svg`,width:`1.009ex`,height:`2.041ex`,role:`img`,focusable:`false`,viewBox:`0 -697 446 902`},w={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},T={style:{"vertical-align":`-0.561ex`},xmlns:`http://www.w3.org/2000/svg`,width:`9.633ex`,height:`2.253ex`,role:`img`,focusable:`false`,viewBox:`0 -748 4257.6 996`},E={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},D={style:{"vertical-align":`-0.025ex`},xmlns:`http://www.w3.org/2000/svg`,width:`1.02ex`,height:`1.025ex`,role:`img`,focusable:`false`,viewBox:`0 -442 451 453`},O={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},k={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`2.828ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 1250 1000`},A={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`1.76ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 778 1000`},j={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`5.364ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 2371 1000`},M={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},N={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`3.726ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 1647 1000`},P={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`1.76ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 778 1000`},F={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`7.459ex`,height:`2.488ex`,role:`img`,focusable:`false`,viewBox:`0 -849.5 3296.8 1099.5`},I={tabindex:`0`},L={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},R={style:{"vertical-align":`-0.65ex`},xmlns:`http://www.w3.org/2000/svg`,width:`8.304ex`,height:`2.347ex`,role:`img`,focusable:`false`,viewBox:`0 -750 3670.3 1037.2`},z={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`8.421ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 3722.3 1000`},B=n(s,[[`render`,function(n,o,s,B,V,H){return a(),t(`div`,null,[o[71]||=i(`h1`,{id:`Euclidean-Hamiltonian-Monte-Carlo`,tabindex:`-1`},[r(`Euclidean Hamiltonian Monte Carlo `),i(`a`,{class:`header-anchor`,href:`#Euclidean-Hamiltonian-Monte-Carlo`,"aria-label":`Permalink to “Euclidean Hamiltonian Monte Carlo”`},`​`)],-1),i(`p`,null,[o[9]||=r(`For mass `,-1),i(`mjx-container`,c,[(a(),t(`svg`,l,[...o[0]||=[i(`g`,{stroke:`currentColor`,fill:`currentColor`,"stroke-width":`0`,transform:`scale(1,-1)`},[i(`g`,{"data-mml-node":`math`,"data-latex":`M`},[i(`g`,{"data-mml-node":`mi`,"data-latex":`M`},[i(`path`,{"data-c":`1D440`,d:`M594 16C594 5 600 0 613 0L736 3C759 4 840 0 859 0C874 0 882 8 882 24C882 34 872 39 851 39C810 39 790 43 790 52C790 55 792 62 795 75L927 602C932 623 942 636 955 641C961 643 979 644 1008 644C1033 644 1044 645 1044 668C1044 678 1034 683 1013 683L882 683C853 683 853 681 840 662L484 108L408 657C404 682 402 683 373 683L237 683C215 683 204 682 204 660C204 649 215 644 236 644C256 644 297 647 297 631C297 629 296 623 293 613L167 110C158 72 135 49 100 42C75 39 42 43 42 16C42 5 48 0 60 0C78 0 141 3 159 3C178 3 242 0 261 0C276 0 283 8 283 24C283 33 276 38 261 39C219 39 198 52 198 78C198 82 199 89 202 100L332 621L415 26C418 9 424 0 434 0C442 0 450 7 459 20L848 627L712 82C706 60 696 47 681 42C675 40 656 39 625 39C604 39 594 37 594 16Z`})])])],-1)]]))]),o[10]||=r(` and log density `,-1),i(`mjx-container`,u,[(a(),t(`svg`,d,[...o[1]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\ell(q)"><g data-mml-node="mi" data-latex="\\ell"><path data-c="2113" d="M317 392C371 473 398 551 398 624C398 678 377 705 336 705C297 705 260 676 223 617C200 580 182 547 169 517C117 398 91 284 91 176L17 104C13 99 11 95 11 92C11 81 16 75 27 75C31 75 53 95 94 135C108 37 146-12 207-12C244-12 289 11 341 58C357 72 365 82 365 88C365 99 360 104 349 104C346 104 341 101 334 94C282 43 240 18 209 18C172 18 153 59 153 142C153 202 152 195 178 221C227 270 274 327 317 392M337 675C357 675 367 659 367 628C367 521 300 396 165 252C179 331 229 515 262 585C291 645 316 675 337 675Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(417,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="mi" data-latex="q" transform="translate(806,0)"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mo" data-latex=")" transform="translate(1258,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g></g></g>`,1)]]))]),o[11]||=r(`, the Hamiltonian is `,-1),i(`mjx-container`,f,[(a(),t(`svg`,p,[...o[2]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="H(q,p)=-\\ell(q)+p^\\mathsf{T}M^{-1}p/2"><g data-mml-node="mi" data-latex="H"><path data-c="1D43B" d="M881 668C881 678 875 683 863 683L736 680L609 683C593 683 586 674 586 659C586 652 589 647 594 646C604 645 612 644 617 644C648 643 665 641 670 640C675 639 678 636 678 631C677 628 676 622 674 613L615 375L321 375L379 602C384 623 393 636 406 641C413 643 430 644 458 644C485 644 496 644 496 668C496 678 490 683 478 683L351 680L223 683C207 683 200 674 200 659C200 652 203 647 209 646C219 645 227 644 232 644C263 643 281 641 286 640C291 639 293 636 293 631C293 629 292 623 289 613L156 82C151 60 141 47 126 42C119 40 101 39 70 39C48 39 39 37 39 15C39 5 45 0 57 0L183 3L246 2C257 2 299 0 310 0C326 0 334 8 334 24C334 34 323 39 302 39C262 39 242 43 242 52C242 52 243 55 245 68L312 336L605 336L538 68C535 53 523 43 503 40C498 39 481 39 452 39C433 39 424 31 424 15C424 5 430 0 442 0L568 3L631 2C642 2 683 0 696 0C712 0 720 8 720 24C720 34 709 39 688 39C647 39 627 43 627 52C627 52 628 55 630 68L764 602C769 623 778 636 791 641C797 643 814 644 843 644C869 644 881 644 881 668Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(881,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="mi" data-latex="q" transform="translate(1270,0)"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mo" data-latex="," transform="translate(1722,0)"><path data-c="2C" d="M139 106C107 106 86 82 86 50C86 20 109-5 139-5C153-5 165-1 174 8L175 0C175-63 154-117 112-160C105-168 101-174 101-178C101-188 105-193 114-193C123-193 135-181 152-158C186-110 203-57 203 0C203 53 185 106 139 106Z"></path></g><g data-mml-node="mi" data-latex="p" transform="translate(2166.7,0)"><path data-c="1D45D" d="M355 442C311 442 269 419 228 373C217 419 186 442 137 442C96 442 66 409 45 344C35 311 30 292 30 286C30 277 35 272 46 272C51 272 54 273 57 275C62 284 65 291 66 298C84 374 107 412 134 412C152 412 161 398 161 371C161 356 159 339 154 321L44-118C35-151 34-155-5-155C-23-155-32-163-32-178C-32-189-26-194-15-194C0-194 52-191 67-191C86-191 146-194 165-194C180-194 187-186 187-170C187-160 178-155 159-155C141-155 114-156 114-144C114-131 155 26 159 43C179 6 209-13 249-13C314-13 371 20 421 87C467 148 490 213 490 280C490 367 438 442 355 442M352 412C391 412 411 382 411 323C411 296 405 260 394 215C371 128 342 71 307 42C286 25 267 16 248 16C219 16 199 29 188 56C179 77 174 92 174 100L225 309C230 331 248 354 276 377C304 400 329 412 352 412Z"></path></g><g data-mml-node="mo" data-latex=")" transform="translate(2669.7,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g></g></g>`,1)]])),o[6]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,m,[...o[3]||=[i(`g`,{stroke:`currentColor`,fill:`currentColor`,"stroke-width":`0`,transform:`scale(1,-1)`},[i(`g`,{"data-mml-node":`math`,"data-latex":`H(q,p)=-\\ell(q)+p^\\mathsf{T}M^{-1}p/2`},[i(`g`,{"data-mml-node":`mo`,"data-latex":`=`},[i(`path`,{"data-c":`3D`,d:`M698 367L80 367C64 367 56 359 56 344C56 329 64 321 80 321L698 321C714 321 722 329 722 344C722 356 711 367 698 367M698 179L80 179C64 179 56 171 56 156C56 141 64 133 80 133L698 133C714 133 722 141 722 156C722 169 711 179 698 179Z`})])])],-1)]])),o[7]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,h,[...o[4]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="H(q,p)=-\\ell(q)+p^\\mathsf{T}M^{-1}p/2"><g data-mml-node="mo" data-latex="-"><path data-c="2212" d="M698 270L80 270C64 270 56 263 56 250C56 237 64 230 80 230L698 230C714 230 722 237 722 250C722 262 710 270 698 270Z"></path></g><g data-mml-node="mi" data-latex="\\ell" transform="translate(778,0)"><path data-c="2113" d="M317 392C371 473 398 551 398 624C398 678 377 705 336 705C297 705 260 676 223 617C200 580 182 547 169 517C117 398 91 284 91 176L17 104C13 99 11 95 11 92C11 81 16 75 27 75C31 75 53 95 94 135C108 37 146-12 207-12C244-12 289 11 341 58C357 72 365 82 365 88C365 99 360 104 349 104C346 104 341 101 334 94C282 43 240 18 209 18C172 18 153 59 153 142C153 202 152 195 178 221C227 270 274 327 317 392M337 675C357 675 367 659 367 628C367 521 300 396 165 252C179 331 229 515 262 585C291 645 316 675 337 675Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(1195,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="mi" data-latex="q" transform="translate(1584,0)"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mo" data-latex=")" transform="translate(2036,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g></g></g>`,1)]])),o[8]||=i(`mjx-break`,{size:`3`},`\xA0`,-1),(a(),t(`svg`,g,[...o[5]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="H(q,p)=-\\ell(q)+p^\\mathsf{T}M^{-1}p/2"><g data-mml-node="mo" data-latex="+"><path data-c="2B" d="M698 274L413 274L413 559C413 575 405 583 389 583C373 583 365 575 365 559L365 274L80 274C64 274 56 266 56 250C56 234 64 226 80 226L365 226L365-59C365-75 373-83 389-83C405-83 413-75 413-59L413 226L698 226C714 226 722 234 722 250C722 263 711 274 698 274Z"></path></g><g data-mml-node="msup" data-latex="p^\\mathsf{T}" transform="translate(1000.2,0)"><g data-mml-node="mi" data-latex="p"><path data-c="1D45D" d="M355 442C311 442 269 419 228 373C217 419 186 442 137 442C96 442 66 409 45 344C35 311 30 292 30 286C30 277 35 272 46 272C51 272 54 273 57 275C62 284 65 291 66 298C84 374 107 412 134 412C152 412 161 398 161 371C161 356 159 339 154 321L44-118C35-151 34-155-5-155C-23-155-32-163-32-178C-32-189-26-194-15-194C0-194 52-191 67-191C86-191 146-194 165-194C180-194 187-186 187-170C187-160 178-155 159-155C141-155 114-156 114-144C114-131 155 26 159 43C179 6 209-13 249-13C314-13 371 20 421 87C467 148 490 213 490 280C490 367 438 442 355 442M352 412C391 412 411 382 411 323C411 296 405 260 394 215C371 128 342 71 307 42C286 25 267 16 248 16C219 16 199 29 188 56C179 77 174 92 174 100L225 309C230 331 248 354 276 377C304 400 329 412 352 412Z"></path></g><g data-mml-node="TeXAtom" transform="translate(536,363) scale(0.707)" data-latex="\\mathsf{T}" data-mjx-texclass="ORD"><g data-mml-node="mi" data-latex="T"><path data-c="1D5B3" d="M644 616L644 688L36 688L36 616L190 616C198 617 204 617 208 617L293 617L293 0L388 0L388 617L472 617C476 617 482 617 490 616Z"></path></g></g></g><g data-mml-node="msup" data-latex="M^{-1}" transform="translate(2067.8,0)"><g data-mml-node="mi" data-latex="M"><path data-c="1D440" d="M594 16C594 5 600 0 613 0L736 3C759 4 840 0 859 0C874 0 882 8 882 24C882 34 872 39 851 39C810 39 790 43 790 52C790 55 792 62 795 75L927 602C932 623 942 636 955 641C961 643 979 644 1008 644C1033 644 1044 645 1044 668C1044 678 1034 683 1013 683L882 683C853 683 853 681 840 662L484 108L408 657C404 682 402 683 373 683L237 683C215 683 204 682 204 660C204 649 215 644 236 644C256 644 297 647 297 631C297 629 296 623 293 613L167 110C158 72 135 49 100 42C75 39 42 43 42 16C42 5 48 0 60 0C78 0 141 3 159 3C178 3 242 0 261 0C276 0 283 8 283 24C283 33 276 38 261 39C219 39 198 52 198 78C198 82 199 89 202 100L332 621L415 26C418 9 424 0 434 0C442 0 450 7 459 20L848 627L712 82C706 60 696 47 681 42C675 40 656 39 625 39C604 39 594 37 594 16Z"></path></g><g data-mml-node="TeXAtom" transform="translate(1130.7,363) scale(0.707)" data-latex="{-1}" data-mjx-texclass="ORD"><g data-mml-node="mo" data-latex="-"><path data-c="2212" d="M698 270L80 270C64 270 56 263 56 250C56 237 64 230 80 230L698 230C714 230 722 237 722 250C722 262 710 270 698 270Z"></path></g><g data-mml-node="mn" data-latex="1" transform="translate(778,0)"><path data-c="31" d="M269 666C228 624 168 603 89 603L89 564C141 564 184 572 217 588L217 82C217 64 213 52 204 47C195 42 170 39 130 39L95 39L95 0C120 2 174 3 257 3C340 3 394 2 419 0L419 39L384 39C343 39 318 42 310 47C302 52 297 64 297 82L297 636C297 660 295 666 269 666Z"></path></g></g></g><g data-mml-node="mi" data-latex="p" transform="translate(4152.1,0)"><path data-c="1D45D" d="M355 442C311 442 269 419 228 373C217 419 186 442 137 442C96 442 66 409 45 344C35 311 30 292 30 286C30 277 35 272 46 272C51 272 54 273 57 275C62 284 65 291 66 298C84 374 107 412 134 412C152 412 161 398 161 371C161 356 159 339 154 321L44-118C35-151 34-155-5-155C-23-155-32-163-32-178C-32-189-26-194-15-194C0-194 52-191 67-191C86-191 146-194 165-194C180-194 187-186 187-170C187-160 178-155 159-155C141-155 114-156 114-144C114-131 155 26 159 43C179 6 209-13 249-13C314-13 371 20 421 87C467 148 490 213 490 280C490 367 438 442 355 442M352 412C391 412 411 382 411 323C411 296 405 260 394 215C371 128 342 71 307 42C286 25 267 16 248 16C219 16 199 29 188 56C179 77 174 92 174 100L225 309C230 331 248 354 276 377C304 400 329 412 352 412Z"></path></g><g data-mml-node="mo" data-latex="/" transform="translate(4655.1,0)"><path data-c="2F" d="M444 718C445 720 445 723 445 726C445 742 437 750 421 750C410 750 403 745 399 734L57-218C56-220 56-223 56-226C56-242 64-250 80-250C91-250 98-245 102-234Z"></path></g><g data-mml-node="mn" data-latex="2" transform="translate(5155.1,0)"><path data-c="32" d="M237 666C186 666 143 648 106 612C69 576 50 534 50 483C50 449 75 424 106 424C136 424 161 450 161 480C161 513 137 536 105 536C102 536 100 536 98 535C117 584 161 627 224 627C306 627 352 556 352 470C352 403 318 331 250 255L62 43C49 28 50 29 50 0L421 0L450 180L417 180C409 129 402 100 396 91C391 86 361 84 306 84L139 84L236 179C304 243 390 312 419 365C439 400 449 435 449 470C449 588 357 666 237 666Z"></path></g></g></g>`,1)]]))]),o[12]||=r(`.`,-1)]),o[72]||=e(`<h2 id="One-leapfrog-step" tabindex="-1">One leapfrog step <a class="header-anchor" href="#One-leapfrog-step" aria-label="Permalink to “One leapfrog step”">​</a></h2><p>Use the gradient at the starting position for a half momentum kick. The updated momentum sets the velocity for the position drift. Evaluating the target at that new position provides the gradient for the final half kick.</p><p>The loop below defines two routines when the package loads. Euclidean HMC uses the first, <code>leapfrog!</code>, which reads <code>gradient</code> and <code>velocity</code>. The second uses the same three updates for a sampler that holds momentum in a factor&#39;s coordinates.</p><div class="backend-comparison" data-backend-comparison data-comparison-title="A complete Euclidean leapfrog step"><div data-backend-pane="source" data-label="Authored method"><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> euclidean_phasepoint</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position, momentum, inverse_mass, control, target, kinetic_velocity) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    logdensity, gradient </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> target</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position, control)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    velocity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> kinetic_velocity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(inverse_mass, momentum)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    energy </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(momentum, velocity) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> -</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> logdensity</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (step, force, drift) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">in</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> ((</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:leapfrog!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:gradient</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:velocity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">                             (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:_factor_leapfrog!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:pulled_gradient</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:pushed_velocity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    @eval</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> @kernel</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> $</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">step</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z; step_size) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (step_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z.</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">$</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">force</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> step_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z.</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">$</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">drift</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (step_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z.</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">$</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">force</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div></div><div data-backend-pane="julia" data-label="Generated Julia"><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (momentum_buffer .</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (step_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> gradient)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">velocity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (velocity_buffer .</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> inverse_mass </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> momentum)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (position_buffer .</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> position </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> step_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> velocity)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">joint10 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> _julia_store!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(joint10_buffer, ws</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">kernels</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">value_and_gradient</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position, control))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">gradient </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> _julia_store!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(gradient_buffer, joint10[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">])</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (momentum_buffer .</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (step_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> gradient)</span></span></code></pre></div><details class="kernel-full-source"><summary>Complete generated Julia transition</summary><a href="/ReactiveKernelMethods.jl/dev/files/generated/samplers/julia/hmc.jl" download="hmc.jl">Download hmc.jl</a><pre tabindex="0" aria-label="hmc.jl"><code>((ws, out, oracle, args)-&gt;begin
        local joint10, energy_error
        local velocity_buffer = ws.banks.velocity_buffer
        local z0_position_buffer = ws.banks.z0_position_buffer
        local z0_gradient_buffer = ws.banks.z0_gradient_buffer
        local gradient_buffer = out[3]
        local momentum_buffer = ws.banks.momentum_buffer
        local position_buffer = out[1]
        local joint10_buffer = ws.banks.joint10_buffer
        position = args[1]
        momentum = args[2]
        uniform = args[3]
        step_size = args[4]
        n_steps = args[5]
        inverse_mass = args[6]
        control = args[7]
        logdensity = args[8]
        gradient = _julia_argument!(gradient_buffer, args[9])
        velocity = (velocity_buffer .= inverse_mass .* momentum)
        energy = dot(momentum, velocity) / 2 - logdensity
        (z0_position, z0_logdensity, z0_gradient) = (_julia_store!(z0_position_buffer, position), logdensity, _julia_store!(z0_gradient_buffer, gradient))
        finite_gradient = _julia_store!(nothing, ws.kernels.compute_finite_gradient(gradient))
        energy0 = _julia_store!(nothing, _from_usable_point(energy, logdensity, finite_gradient))
        let count = _repeat_count(n_steps)
            if iszero(count)
                energy_error = energy - energy0
            else
                for iteration = 1:count
                    momentum = (momentum_buffer .= momentum .+ (step_size / 2) .* gradient)
                    velocity = (velocity_buffer .= inverse_mass .* momentum)
                    position = (position_buffer .= position .+ step_size .* velocity)
                    joint10 = _julia_store!(joint10_buffer, ws.kernels.value_and_gradient(position, control))
                    gradient = _julia_store!(gradient_buffer, joint10[2])
                    momentum = (momentum_buffer .= momentum .+ (step_size / 2) .* gradient)
                end
                velocity = (velocity_buffer .= inverse_mass .* momentum)
                logdensity = joint10[1]
                energy = dot(momentum, velocity) / 2 - logdensity
                energy_error = energy - energy0
            end
        end
        log_acceptance = let traced_argument = -energy_error
                ifelse(isnan(traced_argument) | (logdensity == oftype(logdensity, Inf)), oftype(traced_argument, -Inf), min(zero(traced_argument), traced_argument))
            end
        accepted = log(uniform) &lt; log_acceptance
        if accepted
        else
            (position, logdensity, gradient) = (_julia_store!(position_buffer, z0_position), z0_logdensity, _julia_store!(gradient_buffer, z0_gradient))
        end
        return _julia_outputs!(ws.outputs, out, (position, logdensity, gradient, accepted, log_acceptance, energy_error))
    end)
</code></pre></details></div><div data-backend-pane="jax" data-label="Generated JAX"><div class="language-python" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">python</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">gradient_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray(gradient)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum_2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> momentum_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> step_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> gradient_array</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">velocity_2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> inverse_mass_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> momentum_2</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray(position)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position_2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> position_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> step_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> velocity_2</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">joint10 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> _returned(callbacks.value_and_gradient(position_2, control), </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;value_and_gradient&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, [(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, (</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;result[0]&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, jnp.float64)), (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">None</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)])</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">gradient_2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> _kernel_gradient(_record_input(joint10, ((</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">None</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">None</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">gradient_2_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray(gradient_2)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum_2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> momentum_2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> step_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> gradient_2_array</span></span></code></pre></div><details class="kernel-full-source"><summary>Complete generated JAX module</summary><a href="/ReactiveKernelMethods.jl/dev/files/generated/samplers/jax/hmc.py" download="hmc.py">Download hmc.py</a><pre tabindex="0" aria-label="hmc.py"><code># Generated by ReactiveKernelMethods. Do not edit.
from __future__ import annotations
from types import SimpleNamespace
from collections import namedtuple

BINDINGS = (&quot;value_and_gradient&quot;,)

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

    INPUTS = (&quot;position&quot;, &quot;momentum&quot;, &quot;uniform&quot;, &quot;step_size&quot;, &quot;n_steps&quot;, &quot;inverse_mass&quot;, &quot;control&quot;, &quot;logdensity&quot;, &quot;gradient&quot;,)
    OUTPUTS = (&quot;position&quot;, &quot;logdensity&quot;, &quot;gradient&quot;, &quot;accepted&quot;, &quot;log_acceptance&quot;, &quot;energy_error&quot;,)

    def transition(
        position, momentum, uniform, step_size, n_steps, inverse_mass, control, logdensity,
        gradient,
    ):
        if jnp.ndim(position) != 1 or jnp.shape(momentum) != jnp.shape(position):
            raise ValueError(&#39;momentum must be a vector matching position&#39;)
        if jnp.ndim(position) != 1 or jnp.shape(gradient) != jnp.shape(position):
            raise ValueError(&#39;gradient must be a vector matching position&#39;)
        inverse_mass_array = jnp.asarray(inverse_mass)
        momentum_array = jnp.asarray(momentum)
        velocity = inverse_mass_array * momentum_array
        energy = jnp.asarray(jnp.vdot(momentum_array, velocity) / 2 - logdensity, dtype=jnp.float64)
        (z0_position, z0_logdensity, z0_gradient, z0_energy) = (position, logdensity, gradient, energy)
        z0_gradient_array = jnp.asarray(z0_gradient)
        finite_gradient = jnp.asarray(jnp.all(jnp.isfinite(z0_gradient_array)), dtype=jnp.bool_)
        energy0 = _kernel_energy0(z0_energy, z0_logdensity, finite_gradient)
        count_n_steps = _repeat_count(n_steps)
        def with_n_steps():
            gradient_array = jnp.asarray(gradient)
            momentum_2 = momentum_array + step_size / 2 * gradient_array
            velocity_2 = inverse_mass_array * momentum_2
            position_array = jnp.asarray(position)
            position_2 = position_array + step_size * velocity_2
            joint10 = _returned(callbacks.value_and_gradient(position_2, control), &quot;value_and_gradient&quot;, [(0, (&quot;result[0]&quot;, jnp.float64)), (1, None)])
            gradient_2 = _kernel_gradient(_record_input(joint10, ((0, None), (1, None))))
            gradient_2_array = jnp.asarray(gradient_2)
            momentum_2 = momentum_2 + step_size / 2 * gradient_2_array
            def repeat_n_steps(iteration, carry):
                (position, momentum, gradient, joint10) = carry
                momentum_array_2 = jnp.asarray(momentum)
                gradient_array_2 = jnp.asarray(gradient)
                momentum = momentum_array_2 + step_size / 2 * gradient_array_2
                velocity_3 = inverse_mass_array * momentum
                position_array_2 = jnp.asarray(position)
                position = position_array_2 + step_size * velocity_3
                joint10 = _returned(callbacks.value_and_gradient(position, control), &quot;value_and_gradient&quot;, [(0, (&quot;result[0]&quot;, jnp.float64)), (1, None)])
                gradient = _kernel_gradient(_record_input(joint10, ((0, None), (1, None))))
                gradient_array_3 = jnp.asarray(gradient)
                momentum = momentum + step_size / 2 * gradient_array_3
                return (position, momentum, gradient, joint10)
            (position_2, momentum_2, gradient_2, joint10) = jax.lax.fori_loop(jnp.ones_like(count_n_steps), count_n_steps, repeat_n_steps, (position_2, momentum_2, gradient_2, joint10))
            momentum_2_array = jnp.asarray(momentum_2)
            velocity_2 = inverse_mass_array * momentum_2_array
            logdensity_2 = _kernel_logdensity(_record_input(joint10, ((0, None), (1, None))))
            energy_2 = jnp.asarray(jnp.vdot(momentum_2_array, velocity_2) / 2 - logdensity_2, dtype=jnp.float64)
            energy_error = jnp.asarray(energy_2 - energy0, dtype=jnp.float64)
            return (position_2, logdensity_2, gradient_2, energy_error)
        def without_n_steps():
            energy_error = jnp.asarray(energy - energy0, dtype=jnp.float64)
            return (position, logdensity, gradient, energy_error)
        (position, logdensity, gradient, energy_error) = jax.lax.cond(count_n_steps &gt; 0, with_n_steps, without_n_steps)
        log_acceptance = _kernel_log_acceptance(energy_error, logdensity)
        accepted = _kernel_accepted(uniform, log_acceptance)
        def when_accepted():
            return (position, logdensity, gradient)
        def unless_accepted():
            (position_3, logdensity_3, gradient_3) = (z0_position, z0_logdensity, z0_gradient)
            return (position_3, logdensity_3, gradient_3)
        (position, logdensity, gradient) = jax.lax.cond(_boolean(accepted), when_accepted, unless_accepted)
        return (position, logdensity, gradient, accepted, log_acceptance, energy_error)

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
    def _build_kernel_energy0():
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


        def _from_usable_point(value: ArrayLike, logdensity: ArrayLike, finite_gradient: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`_from_usable_point\` from its authored source.&quot;&quot;&quot;
            from_usable_start = _from_usable_start(value, logdensity)
            usable = from_usable_start
            def else_arm():
                _rk_check(finite_gradient, &quot;the gradient at \`position\` is not finite, and a chain never leaves such a start; give another \`position\`&quot;)
                return None
            branch = jax.lax.cond(finite_gradient, lambda: None, else_arm)
            return usable


        def kernel(energy: ArrayLike, logdensity: ArrayLike, finite_gradient: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`energy0\` from the inputs.&quot;&quot;&quot;
            from_usable_point = _from_usable_point(energy, logdensity, finite_gradient)
            energy0 = from_usable_point
            return jnp.asarray(energy0, dtype=jnp.float64)

        return kernel

    _kernel_energy0 = _build_kernel_energy0()

    def default_value_and_gradient(*args):
        raise ValueError(&quot;supply the JAX callback \\U00000022value_and_gradient\\U00000022 to module.bind(...)&quot;)
    callbacks.value_and_gradient = bindings.get(&quot;value_and_gradient&quot;, default_value_and_gradient)

    def _build_kernel_gradient():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def kernel(x: Any) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`result\` from the inputs.&quot;&quot;&quot;
            x = (x[0], jnp.asarray(x[1]))
            result = x[1]
            return jnp.asarray(result)

        return kernel

    _kernel_gradient = _build_kernel_gradient()

    def _build_kernel_logdensity():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def kernel(x: Any) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`result\` from the inputs.&quot;&quot;&quot;
            x = (x[0], jnp.asarray(x[1]))
            result = x[0]
            return jnp.asarray(result, dtype=jnp.float64)

        return kernel

    _kernel_logdensity = _build_kernel_logdensity()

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


        def kernel(energy_error: ArrayLike, logdensity: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`log_acceptance\` from the inputs.&quot;&quot;&quot;
            proposal_log_acceptance = _proposal_log_acceptance(-energy_error, logdensity)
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
</code></pre></details></div></div><h2 id="The-draws-and-the-Metropolis-decision" tabindex="-1">The draws and the Metropolis decision <a class="header-anchor" href="#The-draws-and-the-Metropolis-decision" aria-label="Permalink to “The draws and the Metropolis decision”">​</a></h2>`,5),i(`p`,null,[o[18]||=r(`A transition starts from a new momentum `,-1),i(`mjx-container`,_,[(a(),t(`svg`,v,[...o[13]||=[i(`g`,{stroke:`currentColor`,fill:`currentColor`,"stroke-width":`0`,transform:`scale(1,-1)`},[i(`g`,{"data-mml-node":`math`,"data-latex":`p\\sim N(0,M)`},[i(`g`,{"data-mml-node":`mi`,"data-latex":`p`},[i(`path`,{"data-c":`1D45D`,d:`M355 442C311 442 269 419 228 373C217 419 186 442 137 442C96 442 66 409 45 344C35 311 30 292 30 286C30 277 35 272 46 272C51 272 54 273 57 275C62 284 65 291 66 298C84 374 107 412 134 412C152 412 161 398 161 371C161 356 159 339 154 321L44-118C35-151 34-155-5-155C-23-155-32-163-32-178C-32-189-26-194-15-194C0-194 52-191 67-191C86-191 146-194 165-194C180-194 187-186 187-170C187-160 178-155 159-155C141-155 114-156 114-144C114-131 155 26 159 43C179 6 209-13 249-13C314-13 371 20 421 87C467 148 490 213 490 280C490 367 438 442 355 442M352 412C391 412 411 382 411 323C411 296 405 260 394 215C371 128 342 71 307 42C286 25 267 16 248 16C219 16 199 29 188 56C179 77 174 92 174 100L225 309C230 331 248 354 276 377C304 400 329 412 352 412Z`})])])],-1)]])),o[15]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,y,[...o[14]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="p\\sim N(0,M)"><g data-mml-node="mo" data-latex="\\sim"><path data-c="223C" d="M597 143C674 166 714 235 717 350C717 361 712 366 701 366C691 366 686 361 685 351C684 308 675 275 657 251C637 224 592 194 548 194C518 194 486 207 453 233C434 248 418 261 406 271C335 333 274 364 222 364C207 364 192 362 177 357C92 332 59 262 56 150C56 139 61 134 72 134C82 134 87 139 88 149C89 192 98 225 116 249C135 275 182 306 225 306C255 306 287 293 320 267C339 252 355 239 367 229C438 167 499 136 551 136C566 136 582 138 597 143Z"></path></g><g data-mml-node="mi" data-latex="N" transform="translate(1050.8,0)"><path data-c="1D441" d="M864 683C845 683 783 680 764 680C745 680 682 683 663 683C648 683 641 675 641 659C641 650 648 645 663 644C705 644 726 631 726 605C726 599 725 592 724 585L616 157L401 662C393 681 391 683 366 683L233 683C209 683 200 681 200 659C200 649 211 644 232 644C274 644 295 643 296 640L163 110C154 71 131 49 95 42C69 39 39 43 39 15C39 5 45 0 56 0C74 0 136 3 155 3C174 3 238 0 257 0C272 0 279 8 279 24C279 33 271 38 255 39C214 40 194 53 194 78C194 83 195 90 197 100L326 611L576 21C582 7 590 0 599 0C608 0 614 8 618 24L757 574C770 625 798 643 860 644C874 645 881 653 881 669C878 678 877 683 864 683Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(1931.8,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="mn" data-latex="0" transform="translate(2320.8,0)"><path data-c="30" d="M249-22C390-22 460 92 460 320C460 473 428 575 365 625C330 652 291 666 250 666C109 666 39 551 39 320C39 136 88-22 249-22M361 524C368 489 371 425 371 332C371 240 367 172 360 128C347 48 310 8 249 8C226 8 203 17 182 34C155 57 139 104 132 176C129 201 128 253 128 332C128 419 131 480 136 513C145 568 163 603 191 618C213 630 232 636 249 636C314 636 350 583 361 524Z"></path></g><g data-mml-node="mo" data-latex="," transform="translate(2820.8,0)"><path data-c="2C" d="M139 106C107 106 86 82 86 50C86 20 109-5 139-5C153-5 165-1 174 8L175 0C175-63 154-117 112-160C105-168 101-174 101-178C101-188 105-193 114-193C123-193 135-181 152-158C186-110 203-57 203 0C203 53 185 106 139 106Z"></path></g><g data-mml-node="mi" data-latex="M" transform="translate(3265.4,0)"><path data-c="1D440" d="M594 16C594 5 600 0 613 0L736 3C759 4 840 0 859 0C874 0 882 8 882 24C882 34 872 39 851 39C810 39 790 43 790 52C790 55 792 62 795 75L927 602C932 623 942 636 955 641C961 643 979 644 1008 644C1033 644 1044 645 1044 668C1044 678 1034 683 1013 683L882 683C853 683 853 681 840 662L484 108L408 657C404 682 402 683 373 683L237 683C215 683 204 682 204 660C204 649 215 644 236 644C256 644 297 647 297 631C297 629 296 623 293 613L167 110C158 72 135 49 100 42C75 39 42 43 42 16C42 5 48 0 60 0C78 0 141 3 159 3C178 3 242 0 261 0C276 0 283 8 283 24C283 33 276 38 261 39C219 39 198 52 198 78C198 82 199 89 202 100L332 621L415 26C418 9 424 0 434 0C442 0 450 7 459 20L848 627L712 82C706 60 696 47 681 42C675 40 656 39 625 39C604 39 594 37 594 16Z"></path></g><g data-mml-node="mo" data-latex=")" transform="translate(4309.4,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g></g></g>`,1)]]))]),o[19]||=r(` and ends with a uniform number for the acceptance test. Both are arguments of the method with their draw as the default. The momentum is `,-1),i(`mjx-container`,b,[(a(),t(`svg`,x,[...o[16]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="M^{1/2}\\xi"><g data-mml-node="msup" data-latex="M^{1/2}"><g data-mml-node="mi" data-latex="M"><path data-c="1D440" d="M594 16C594 5 600 0 613 0L736 3C759 4 840 0 859 0C874 0 882 8 882 24C882 34 872 39 851 39C810 39 790 43 790 52C790 55 792 62 795 75L927 602C932 623 942 636 955 641C961 643 979 644 1008 644C1033 644 1044 645 1044 668C1044 678 1034 683 1013 683L882 683C853 683 853 681 840 662L484 108L408 657C404 682 402 683 373 683L237 683C215 683 204 682 204 660C204 649 215 644 236 644C256 644 297 647 297 631C297 629 296 623 293 613L167 110C158 72 135 49 100 42C75 39 42 43 42 16C42 5 48 0 60 0C78 0 141 3 159 3C178 3 242 0 261 0C276 0 283 8 283 24C283 33 276 38 261 39C219 39 198 52 198 78C198 82 199 89 202 100L332 621L415 26C418 9 424 0 434 0C442 0 450 7 459 20L848 627L712 82C706 60 696 47 681 42C675 40 656 39 625 39C604 39 594 37 594 16Z"></path></g><g data-mml-node="TeXAtom" transform="translate(1130.7,363) scale(0.707)" data-latex="{1/2}" data-mjx-texclass="ORD"><g data-mml-node="mn" data-latex="1"><path data-c="31" d="M269 666C228 624 168 603 89 603L89 564C141 564 184 572 217 588L217 82C217 64 213 52 204 47C195 42 170 39 130 39L95 39L95 0C120 2 174 3 257 3C340 3 394 2 419 0L419 39L384 39C343 39 318 42 310 47C302 52 297 64 297 82L297 636C297 660 295 666 269 666Z"></path></g><g data-mml-node="mo" data-latex="/" transform="translate(500,0)"><path data-c="2F" d="M444 718C445 720 445 723 445 726C445 742 437 750 421 750C410 750 403 745 399 734L57-218C56-220 56-223 56-226C56-242 64-250 80-250C91-250 98-245 102-234Z"></path></g><g data-mml-node="mn" data-latex="2" transform="translate(1000,0)"><path data-c="32" d="M237 666C186 666 143 648 106 612C69 576 50 534 50 483C50 449 75 424 106 424C136 424 161 450 161 480C161 513 137 536 105 536C102 536 100 536 98 535C117 584 161 627 224 627C306 627 352 556 352 470C352 403 318 331 250 255L62 43C49 28 50 29 50 0L421 0L450 180L417 180C409 129 402 100 396 91C391 86 361 84 306 84L139 84L236 179C304 243 390 312 419 365C439 400 449 435 449 470C449 588 357 666 237 666Z"></path></g></g></g><g data-mml-node="mi" data-latex="\\xi" transform="translate(2241.4,0)"><path data-c="1D709" d="M101 420C101 375 121 340 161 315C69 244 23 174 23 105C23 70 40 42 52 24C69 7 86-6 105-16C154-37 226-64 286-88C307-98 318-101 318-127C318-152 299-175 274-175C246-175 218-165 190-144C185-141 180-139 177-139C168-139 163-144 163-153C163-158 169-165 180-174C207-195 238-205 274-205C331-205 380-152 380-95C380-58 364-34 331-21L271 2C242 13 222 20 211 25L152 48C105 67 81 96 81 133C81 200 149 271 198 297C222 289 251 285 284 285C347 285 379 296 379 319C379 340 351 350 295 350C265 350 238 346 214 339C196 358 187 382 187 412C187 485 239 549 291 575C304 561 325 554 355 554C416 554 446 566 446 589C446 610 418 620 361 620C338 620 318 618 301 615C299 624 298 633 298 643C298 652 300 665 303 680C303 691 298 697 287 697C272 697 265 679 265 644C265 637 267 626 271 609C190 584 101 516 101 420M362 590C376 590 389 589 400 587C388 585 373 584 356 584C343 584 333 585 326 588C335 589 347 590 362 590M294 320C309 320 323 319 334 318C323 315 307 314 287 314C274 314 262 315 253 318C265 319 279 320 294 320Z"></path></g></g></g>`,1)]]))]),o[20]||=r(` for standard normal numbers `,-1),i(`mjx-container`,S,[(a(),t(`svg`,C,[...o[17]||=[i(`g`,{stroke:`currentColor`,fill:`currentColor`,"stroke-width":`0`,transform:`scale(1,-1)`},[i(`g`,{"data-mml-node":`math`,"data-latex":`\\xi`},[i(`g`,{"data-mml-node":`mi`,"data-latex":`\\xi`},[i(`path`,{"data-c":`1D709`,d:`M101 420C101 375 121 340 161 315C69 244 23 174 23 105C23 70 40 42 52 24C69 7 86-6 105-16C154-37 226-64 286-88C307-98 318-101 318-127C318-152 299-175 274-175C246-175 218-165 190-144C185-141 180-139 177-139C168-139 163-144 163-153C163-158 169-165 180-174C207-195 238-205 274-205C331-205 380-152 380-95C380-58 364-34 331-21L271 2C242 13 222 20 211 25L152 48C105 67 81 96 81 133C81 200 149 271 198 297C222 289 251 285 284 285C347 285 379 296 379 319C379 340 351 350 295 350C265 350 238 346 214 339C196 358 187 382 187 412C187 485 239 549 291 575C304 561 325 554 355 554C416 554 446 566 446 589C446 610 418 620 361 620C338 620 318 618 301 615C299 624 298 633 298 643C298 652 300 665 303 680C303 691 298 697 287 697C272 697 265 679 265 644C265 637 267 626 271 609C190 584 101 516 101 420M362 590C376 590 389 589 400 587C388 585 373 584 356 584C343 584 333 585 326 588C335 589 347 590 362 590M294 320C309 320 323 319 334 318C323 315 307 314 287 314C274 314 262 315 253 318C265 319 279 320 294 320Z`})])])],-1)]]))]),o[21]||=r(`, which `,-1),o[22]||=i(`code`,null,`kinetic_momentum`,-1),o[23]||=r(` computes for a diagonal or a dense inverse mass. A caller that supplies `,-1),o[24]||=i(`code`,null,`momentum`,-1),o[25]||=r(` and `,-1),o[26]||=i(`code`,null,`uniform`,-1),o[27]||=r(` repeats a step exactly. A caller that passes a stream, `,-1),o[28]||=i(`code`,null,`rng = random_stream(key)`,-1),o[29]||=r(`, lets the method draw, and compiled Julia and JAX then compute the draws from the same key by the same definition (`,-1),o[30]||=i(`a`,{href:`./../draws`},`Random draws`,-1),o[31]||=r(` says how far they agree).`,-1)]),o[73]||=e(`<p>The transition keeps a copy <code>z0</code> of the initial phase point, applies the leapfrog step a fixed number of times, and compares the two energies. A rejected proposal copies <code>z0</code> back. The copy holds the log density and gradient as well as the position and momentum, so a rejection evaluates nothing.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> hmc!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z; rng </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> nothing</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, kinetic_momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> nothing</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, step_size, n_steps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> kinetic_momentum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">inverse_mass, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">randn</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position))),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        uniform </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> rand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng)) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> momentum</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    z0 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> copy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    finite_gradient </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> all</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">isfinite</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(z0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">gradient))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    energy0 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> _from_usable_point</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">energy, z0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity, finite_gradient)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> _ </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">in</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">n_steps</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        leapfrog!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z; step_size)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    energy_error </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">energy </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> energy0</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    log_acceptance </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> _proposal_log_acceptance</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">energy_error, z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    accepted </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(uniform) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_acceptance</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    accepted </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">||</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> copy!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z, z0)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> accepted, log_acceptance, energy_error</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div>`,2),i(`p`,null,[o[34]||=r(`The four samplers with an acceptance test share one rule. A proposal whose log density is NaN or `,-1),o[35]||=i(`code`,null,`Inf`,-1),o[36]||=r(` is refused, and every other one is taken with probability `,-1),i(`mjx-container`,w,[(a(),t(`svg`,T,[...o[32]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\min(1,e^{r})"><g data-mml-node="mo" data-latex="\\min"><path data-c="6D" d="M315 413C361 413 384 378 384 307L384 79C384 60 381 48 374 44C367 40 344 38 307 38L307 0L423 3L538 0L538 38C501 38 479 40 472 44C465 48 461 60 461 79L461 259C461 339 513 413 590 413C637 413 660 378 660 307L660 79C660 60 656 48 649 44C642 40 619 38 582 38L582 0L698 3L813 0L813 38C781 38 760 39 750 42C740 45 736 52 736 64L736 251C736 298 734 331 731 350C721 411 676 442 597 442C534 442 487 413 455 354C441 413 397 442 322 442C259 442 211 412 179 352L179 442L32 431L32 393C68 393 90 390 98 384C106 378 109 365 109 342L109 79C109 60 105 48 98 44C91 40 69 38 32 38L32 0L148 3L263 0L263 38C226 38 203 40 196 44C189 48 185 60 185 79L185 259C185 340 238 413 315 413Z"></path><path data-c="69" d="M194 601C194 631 169 657 139 657C109 657 83 631 83 601C83 571 108 544 138 544C169 544 194 570 194 601M143 3L247 0L247 39C214 39 194 41 188 45C182 49 180 60 180 78L180 445L37 433L37 395C70 395 91 392 98 387C105 382 108 368 108 345L108 79C108 60 105 48 98 44C91 40 69 39 33 39L33 0Z" transform="translate(833,0)"></path><path data-c="6E" d="M314 413C359 413 382 378 382 307L382 79C382 60 379 48 372 44C365 40 343 38 306 38L306 0L421 3L535 0L535 38C503 38 482 39 472 42C462 45 458 52 458 64L458 251C458 298 457 331 454 350C444 411 399 442 320 442C257 442 210 412 179 352L179 442L32 431L32 393C68 393 90 390 98 384C106 378 109 365 109 342L109 79C109 60 105 48 98 44C91 40 69 38 32 38L32 0L147 3L261 0L261 38C224 38 203 40 196 44C189 48 185 60 185 79L185 259C185 340 236 413 314 413Z" transform="translate(1111,0)"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(1667,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="mn" data-latex="1" transform="translate(2056,0)"><path data-c="31" d="M269 666C228 624 168 603 89 603L89 564C141 564 184 572 217 588L217 82C217 64 213 52 204 47C195 42 170 39 130 39L95 39L95 0C120 2 174 3 257 3C340 3 394 2 419 0L419 39L384 39C343 39 318 42 310 47C302 52 297 64 297 82L297 636C297 660 295 666 269 666Z"></path></g><g data-mml-node="mo" data-latex="," transform="translate(2556,0)"><path data-c="2C" d="M139 106C107 106 86 82 86 50C86 20 109-5 139-5C153-5 165-1 174 8L175 0C175-63 154-117 112-160C105-168 101-174 101-178C101-188 105-193 114-193C123-193 135-181 152-158C186-110 203-57 203 0C203 53 185 106 139 106Z"></path></g><g data-mml-node="msup" data-latex="e^{r}" transform="translate(3000.7,0)"><g data-mml-node="mi" data-latex="e"><path data-c="1D452" d="M124 129C124 153 129 186 139 227L188 227C253 227 303 235 339 250C372 264 394 284 405 309C412 326 415 342 415 355C415 410 363 442 307 442C268 442 229 432 190 412C113 372 46 281 46 171C46 69 105-11 204-11C257-11 304 2 345 27C379 48 404 69 420 90C427 99 430 106 430 109C430 120 425 126 414 126C409 126 404 122 398 114C365 70 324 42 277 30C246 22 223 18 206 18C149 18 124 72 124 129M375 355C375 289 311 256 182 256L147 256C166 322 194 366 232 387C262 404 287 413 307 413C343 413 375 391 375 355Z"></path></g><g data-mml-node="TeXAtom" transform="translate(499,363) scale(0.707)" data-latex="{r}" data-mjx-texclass="ORD"><g data-mml-node="mi" data-latex="r"><path data-c="1D45F" d="M436 374C436 416 395 442 351 442C302 442 261 419 227 372C217 411 183 442 136 442C95 442 65 410 44 345C34 312 29 293 29 287C29 278 34 273 45 273C50 273 53 274 56 276C61 285 64 292 65 299C83 375 106 413 133 413C150 413 159 399 159 371C159 358 154 331 144 290L87 63C84 50 78 24 78 19C78-1 89-11 110-11C130-11 143-1 150 19L169 91C180 134 187 162 190 175L221 303C223 311 231 324 244 343C271 381 302 413 351 413C363 413 373 411 382 406C352 397 337 378 337 351C337 325 351 312 378 312C411 312 436 341 436 374Z"></path></g></g></g><g data-mml-node="mo" data-latex=")" transform="translate(3868.6,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g></g></g>`,1)]]))]),o[37]||=r(` for the log ratio `,-1),i(`mjx-container`,E,[(a(),t(`svg`,D,[...o[33]||=[i(`g`,{stroke:`currentColor`,fill:`currentColor`,"stroke-width":`0`,transform:`scale(1,-1)`},[i(`g`,{"data-mml-node":`math`,"data-latex":`r`},[i(`g`,{"data-mml-node":`mi`,"data-latex":`r`},[i(`path`,{"data-c":`1D45F`,d:`M436 374C436 416 395 442 351 442C302 442 261 419 227 372C217 411 183 442 136 442C95 442 65 410 44 345C34 312 29 293 29 287C29 278 34 273 45 273C50 273 53 274 56 276C61 285 64 292 65 299C83 375 106 413 133 413C150 413 159 399 159 371C159 358 154 331 144 290L87 63C84 50 78 24 78 19C78-1 89-11 110-11C130-11 143-1 150 19L169 91C180 134 187 162 190 175L221 303C223 311 231 324 244 343C271 381 302 413 351 413C363 413 373 411 382 406C352 397 337 378 337 351C337 325 351 312 378 312C411 312 436 341 436 374Z`})])])],-1)]]))]),o[38]||=r(`, here the energy change with the other sign.`,-1)]),o[74]||=e(`<div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@traceable</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> _proposal_log_acceptance</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_ratio, logdensity) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">isnan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_ratio) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (logdensity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(logdensity, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Inf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_ratio, </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Inf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">),</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        min</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_ratio), log_ratio))</span></span></code></pre></div><p>A chain never leaves a start whose own log density is NaN or <code>Inf</code>, nor one whose gradient is not finite, so <code>_from_usable_point</code> refuses such a start with an <code>ArgumentError</code>. A start at <code>-Inf</code> with a finite gradient is no fault: the first trajectory that ends at a finite log density is taken.</p><details class="kernel-full-source"><summary>Complete HMC transition and public constructor</summary><a href="/ReactiveKernelMethods.jl/dev/files/src/hamiltonian.jl" download="hamiltonian.jl">Download hamiltonian.jl</a><pre tabindex="0" aria-label="hamiltonian.jl"><code># The metric that a caller gives: the variances of a diagonal one, or a square matrix. A matrix that is not symmetric has a
# refusal of its own, since \`L * L&#39;\` can differ from its transpose by rounding and is then no less positive definite. It
# is refused all the same: which of the two halves counts is the caller&#39;s choice.
function _check_inverse_mass(mass)
    finite = all(isfinite, mass)
    if finite &amp;&amp; mass isa AbstractMatrix &amp;&amp; !LinearAlgebra.issymmetric(mass)
        i, j = Tuple(findfirst(at -&gt; mass[at] != mass[at[2], at[1]], CartesianIndices(mass)))
        throw(ArgumentError(&quot;inverse_mass must be symmetric, and here inverse_mass[$i, $j] is $(mass[i, j]) and &quot; *
            &quot;inverse_mass[$j, $i] is $(mass[j, i]). A product such as \`L * L&#39;\` can differ so by rounding. Give &quot; *
            &quot;\`Symmetric(M)\`, which takes the upper half of \`M\`, or \`Symmetric(M, :L)\`, which takes the lower one&quot;))
    end
    finite &amp;&amp; (mass isa AbstractVector ? all(&gt;(0), mass) : LinearAlgebra.isposdef(mass)) ||
        throw(ArgumentError(&quot;inverse_mass must be positive definite&quot;))
    nothing
end

# A point z = (q, p) of H(q, p) = p&#39; M⁻¹ p / 2 - logdensity(q).
@kernel euclidean_phasepoint(position, momentum, inverse_mass, control, target, kinetic_velocity) = begin
    logdensity, gradient = target(position, control)
    velocity = kinetic_velocity(inverse_mass, momentum)
    energy = dot(momentum, velocity) / 2 - logdensity
end
# The same point where the target reads the data of its model. They are an input of the method, as the metric and the
# control are, so no copy of a point holds them.
@kernel _data_phasepoint(position, momentum, inverse_mass, control, target, kinetic_velocity, data) = begin
    logdensity, gradient = target(position, control, data)
    velocity = kinetic_velocity(inverse_mass, momentum)
    energy = dot(momentum, velocity) / 2 - logdensity
end

# p ~ N(0, M), n_steps leapfrog steps, and a Metropolis test of the end point.
# \`kinetic_momentum(M⁻¹, ξ)\` is M^½ ξ for standard normal numbers ξ. A caller that
# supplies \`momentum\` and \`uniform\` repeats a step and needs neither \`rng\` nor
# \`kinetic_momentum\`.
@kernel hmc!(z; rng = nothing, kinetic_momentum = nothing, step_size, n_steps,
        momentum = kinetic_momentum(z.inverse_mass, randn(rng, length(z.position))),
        uniform = rand(rng)) = begin
    z.momentum = momentum
    z0 = copy(z)
    finite_gradient = all(isfinite.(z0.gradient))
    energy0 = _from_usable_point(z0.energy, z0.logdensity, finite_gradient)
    for _ in 1:n_steps
        leapfrog!(z; step_size)
    end
    energy_error = z.energy - energy0
    log_acceptance = _proposal_log_acceptance(-energy_error, z.logdensity)
    accepted = log(uniform) &lt; log_acceptance
    accepted || copy!(z, z0)
    return accepted, log_acceptance, energy_error
end

# The momentum p ~ N(0, inverse_mass^-1) and the uniform of the acceptance test.
# This stands outside the constructor: a function in there that assigns
# \`momentum\` would assign the constructor&#39;s argument of that name, which all
# chains of the sampler share.
_momentum_draw(::Type{T}) where T = function (rng, entry)
    standard_normal = randn(rng, T, length(entry.position))
    A = entry.inverse_mass
    momentum = A isa AbstractVector ? standard_normal ./ sqrt.(A) :
        LinearAlgebra.cholesky(LinearAlgebra.Symmetric(A)).U \\ standard_normal
    (; momentum, uniform=rand(rng, T))
end

&quot;&quot;&quot;
    hamiltonian_monte_carlo(; logdensity, ad_backend, position, step_size, n_steps, ...)
    hamiltonian_monte_carlo(value_and_gradient; position, momentum, uniform, rng,
                            step_size, n_steps, inverse_mass=ones(...), control=(),
                            cached=nothing)

Construct a fixed-length Euclidean HMC transition. Julia draws a new momentum
from the normal distribution with covariance \`inv(inverse_mass)\` and an
independent acceptance uniform per step, or both draws can be supplied for
replay. Pass an RNG to \`transition!(prepared, rng)\` for a seeded chain.

With a stream, \`rng = random_stream(key)\`, the step draws both inside its
method, and every target computes the draws from the same key by the same
definition ([\`random_stream\`](@ref) says how far they agree). Pass each
transition its own stream,
\`transition!(prepared; rng=random_stream(seed, t, 0))\`, or a Julia generator,
\`transition!(prepared, rng)\`, which gives each step one key. The result then
also holds \`rng\`, the stream after the step&#39;s draws. With a matrix as inverse
mass the step factors it for each draw, as the draw at
\`transition!(prepared, rng)\` does. A \`Float32\` position takes the stream&#39;s
normal numbers rounded to \`Float32\`.

The inverse mass can be a diagonal
vector or a symmetric positive-definite matrix. \`cached=(logdensity, gradient)\`
saves the initial target evaluation. A rejected transition returns the
original position, density and gradient together.

To supply the model alone, omit the positional argument. Give \`logdensity\`
a kernel with one scalar result and \`ad_backend\` the backend that
differentiates it in the position, as for [\`reactive_nuts_method\`](@ref).
Pass the data as \`control\` for a kernel of the position and the data.
Leave \`control=()\` for a kernel of the position alone.

The joint callable accepts \`(position, control)\` and returns the log density
and its gradient. It writes neither argument. It may fill and return the same
gradient array at every call, as a kernel made by \`prepare_nonallocating\` does:
the step keeps its own copy of what it saves, under \`run!\` and under
\`transition!\`. The \`gradient\` that a call or \`cached\` gives may be that array
too. Use \`module.bind(value_and_gradient=...)\` to supply its
JAX implementation when constructing the method with a plain Julia callable.
The energy error is the proposed Hamiltonian minus the initial Hamiltonian.

A proposal whose log density is NaN or \`Inf\` is refused, and so is a start
there, with an \`ArgumentError\`: the chain would never leave it. The same holds
for a start with a gradient that is not finite. A start at \`-Inf\` is left with
the first trajectory that ends at a finite log density. Its energy error is
\`-Inf\`.
&quot;&quot;&quot;
Base.@nospecializeinfer function hamiltonian_monte_carlo(@nospecialize(value_and_gradient=nothing);
        @nospecialize(logdensity=nothing), @nospecialize(ad_backend=nothing),
        position::AbstractVector{T}, momentum=nothing,
        uniform=nothing, rng=nothing, step_size, n_steps::Integer,
        inverse_mass=ones(eltype(position),length(position)), control=(),
        cached=nothing) where {T&lt;:Union{Float32,Float64}}
    joint = _method_target(&quot;hamiltonian_monte_carlo&quot;, value_and_gradient, logdensity, ad_backend, T, typeof(control))
    inside = !isnothing(rng)
    draws, random_inputs = inside ? _stream_variates(position, rng, :momentum, momentum, uniform) :
        _initial_variates(position, :momentum, momentum, uniform)
    q = Vector{T}(position)
    n_steps &gt;= 0 || throw(ArgumentError(&quot;n_steps must be nonnegative&quot;))
    dt = T(step_size)
    isfinite(dt) &amp;&amp; dt &gt; 0 || throw(ArgumentError(&quot;step_size must be finite and positive&quot;))
    diagonal = inverse_mass isa AbstractVector
    expected = diagonal ? (length(q),) : (length(q), length(q))
    size(inverse_mass) == expected || throw(DimensionMismatch(&quot;inverse mass has wrong shape&quot;))
    mass = diagonal ? Vector{T}(inverse_mass) : Matrix{T}(inverse_mass)
    _check_inverse_mass(mass)
    cache = _target_cache(q, cached)
    _check_cached(cache)
    entry = (; position=q, draws..., step_size=dt, n_steps=Int(n_steps), inverse_mass=mass, control, cache...)
    hints = (; logdensity=zero(T), gradient=q, velocity=q)
    target = _sampler_binding(:value_and_gradient, joint)
    kinetic_velocity = _sampler_binding(:velocity, diagonal ? _nuts_diagonal_velocity : _nuts_dense_velocity)
    outputs = (:position, :logdensity, :gradient, :accepted, :log_acceptance, :energy_error)
    if inside
        # A step that draws inside turns its standard normal numbers into a
        # momentum itself, and returns its stream after the draws.
        kinetic_momentum = diagonal ? _typed_kernel(_nuts_diagonal_momentum, :momentum; metric=Vector{T}, z=Vector{T}) :
            _typed_kernel(_dense_momentum, :momentum; metric=Matrix{T}, z=Vector{T})
        # Written out, since \`(; bindings..., kinetic_momentum)\` is a \`merge\`
        # that Julia compiles for the type of each new target.
        bindings = (; target, kinetic_velocity, kinetic_momentum)
        hints = (; hints..., kinetic_momentum=q)
        outputs = (outputs..., :rng)
    else
        bindings = (; target, kinetic_velocity)
    end
    _standard_transition(euclidean_phasepoint, hmc!, entry, outputs, bindings, target;
        hints, draw=inside ? _stream_key : _momentum_draw(T), random_inputs)
end
</code></pre></details>`,3),i(`p`,null,[o[44]||=r(`The current kicks add `,-1),i(`mjx-container`,O,[(a(),t(`svg`,k,[...o[39]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\nabla\\ell=-\\nabla U"><g data-mml-node="mi" data-latex="\\nabla"><path data-c="2207" d="M780 657C783 664 785 669 785 671C785 679 776 683 759 683L73 683C56 683 47 679 47 670L387-13C394-26 403-33 416-33C429-33 438-26 445-13M445 72L179 605L710 605Z"></path></g><g data-mml-node="mi" data-latex="\\ell" transform="translate(833,0)"><path data-c="2113" d="M317 392C371 473 398 551 398 624C398 678 377 705 336 705C297 705 260 676 223 617C200 580 182 547 169 517C117 398 91 284 91 176L17 104C13 99 11 95 11 92C11 81 16 75 27 75C31 75 53 95 94 135C108 37 146-12 207-12C244-12 289 11 341 58C357 72 365 82 365 88C365 99 360 104 349 104C346 104 341 101 334 94C282 43 240 18 209 18C172 18 153 59 153 142C153 202 152 195 178 221C227 270 274 327 317 392M337 675C357 675 367 659 367 628C367 521 300 396 165 252C179 331 229 515 262 585C291 645 316 675 337 675Z"></path></g></g></g>`,1)]])),o[42]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,A,[...o[40]||=[i(`g`,{stroke:`currentColor`,fill:`currentColor`,"stroke-width":`0`,transform:`scale(1,-1)`},[i(`g`,{"data-mml-node":`math`,"data-latex":`\\nabla\\ell=-\\nabla U`},[i(`g`,{"data-mml-node":`mo`,"data-latex":`=`},[i(`path`,{"data-c":`3D`,d:`M698 367L80 367C64 367 56 359 56 344C56 329 64 321 80 321L698 321C714 321 722 329 722 344C722 356 711 367 698 367M698 179L80 179C64 179 56 171 56 156C56 141 64 133 80 133L698 133C714 133 722 141 722 156C722 169 711 179 698 179Z`})])])],-1)]])),o[43]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,j,[...o[41]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\nabla\\ell=-\\nabla U"><g data-mml-node="mo" data-latex="-"><path data-c="2212" d="M698 270L80 270C64 270 56 263 56 250C56 237 64 230 80 230L698 230C714 230 722 237 722 250C722 262 710 270 698 270Z"></path></g><g data-mml-node="mi" data-latex="\\nabla" transform="translate(778,0)"><path data-c="2207" d="M780 657C783 664 785 669 785 671C785 679 776 683 759 683L73 683C56 683 47 679 47 670L387-13C394-26 403-33 416-33C429-33 438-26 445-13M445 72L179 605L710 605Z"></path></g><g data-mml-node="mi" data-latex="U" transform="translate(1611,0)"><path data-c="1D448" d="M642 680C623 680 559 683 540 683C525 683 518 675 518 659C518 650 525 645 539 644C582 644 603 631 603 605C603 599 602 592 600 585L511 232C496 175 467 126 424 84C377 39 325 17 269 17C195 17 152 67 152 141L153 150C153 169 156 191 163 217L259 602C264 623 273 636 286 641C292 643 309 644 338 644C364 644 375 644 375 668C375 678 369 683 358 683L231 680L104 683C88 683 81 674 81 659C81 652 84 647 89 646C99 645 107 644 112 644C143 643 161 641 166 640C171 639 173 636 173 631C173 629 172 622 169 611L74 230C69 211 67 192 67 172C67 57 150-22 265-22C330-22 390 3 445 54C498 102 532 158 548 223L636 574C649 625 677 643 739 644C753 645 760 653 760 668L760 672C757 679 752 683 743 683C724 683 661 680 642 680Z"></path></g></g></g>`,1)]]))]),o[45]||=r(`, giving the same momentum update as subtracting the potential gradient in the archived RK integrator.`,-1)]),o[75]||=e(`<div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> leapfrog!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(phasepoint; stepsize) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    @.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> phasepoint</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">mom </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(stepsize, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> stepsize </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> phasepoint</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">dham_dpos   </span><span style="--shiki-light:#62687b;--shiki-dark:#818e99;"># typed half-step</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    @.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> phasepoint</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">pos </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">                       stepsize </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> phasepoint</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">dham_dmom</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    @.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> phasepoint</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">mom </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(stepsize, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> stepsize </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> phasepoint</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">dham_dpos</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><details class="kernel-full-source"><summary>Archived phase point and leapfrog</summary><a href="/ReactiveKernelMethods.jl/dev/files/docs/examples/archived_nuts_kernel.jl" download="archived_nuts_kernel.jl">Download archived_nuts_kernel.jl</a><pre tabindex="0" aria-label="archived_nuts_kernel.jl"><code># ReactiveHMC-STRUCTURE \`@kernel\` NUTS AUTHORING FIXTURE — FINAL executable-integration surface.
# implicit-field, no-Ref (two-direct-branch direction), runtime rng, RK-visible leapfrog!/refresh_momentum!!/
# copy!!, \`!!\` public entry, pot_f + grad_f as alternative pot producers (pot_f RESTORED), no author effect
# declarations, and a concrete registered zero-allocation stats callback over compiler-owned diagnostics state.
#
# Algorithm-STRUCTURE reference (NOT a bitwise target): ReactiveHMC.jl v0.1.0 (781sB @ ca9ea4ca) —
# phasepoints.jl / integrators.jl / nuts.jl / adaptation.jl. Semantic fidelity, not token/bitwise.
#
# LOCKED FORMS + integration corrections honored:
#  A) leapfrog! is an RK-authored FREE @kernel with visible ordered effects; step_f=partial(leapfrog!;ε).
#  A2) refresh_momentum!! is an RK-authored FREE @kernel (SOURCE MUTATION ONLY: Random.randn! + LinearAlgebra
#      .lmul!) invoked by public nuts!! on the owned init phasepoint BEFORE step!; the mom write invalidates
#      the kinetic/momentum closure (recomputed by the scheduler on next read), dpot stays current.
#  B) implicit-field methods; NO Ref/fwdbwd/current-view; explicit FIXED physical owned init/fwd/bwd; direction
#     is TWO DIRECT PHYSICAL-ENDPOINT BRANCH CALLS with a CONCRETE endpoint actual threaded as a plain formal.
#  C) public \`@kernel nuts!!(state; rng)\` refreshes momentum then mutates compiler-owned concrete state +
#     \`return state\` (result===state, fixed shape/type, 0-B, no RefValue).
#  GRAD: euclidean_phasepoint takes pot_f + grad_f as ALTERNATIVE producers of pot (pot_f RESTORED per user
#     directive 2026-08-27T10:18:56 — its earlier removal was unauthorized); grad_f additionally produces dpot.
#     pot_f is a shared-by-identity authority retained even when the planner selects grad_f for pot. The build
#     hook passes the in-place pgrad!(g,x)::T unchanged; the factory binds it to each endpoint&#39;s dpot_dpos + pot.
#  RNG is a TYPED RUNTIME arg, NOT sampler state; \`step!(rng)\` threads it; \`nuts!!\` calls refresh + step!(state,rng).
#  RESET/COPY use the RK-CORE registered structural strong-update \`copy!!(dest, src)\` (result===dest).
#  DIAGNOSTICS: nuts_state owns n_steps/reached_depth/acceptance_rate (+ existing dham/diverged); reset! zeros
#     them per transition; the registered stats_f (nuts_stats!) increments n_steps ONCE per collectstats!/leaf
#     and records acceptance data — n_steps is produced by the callback, independent of pgrad + body marker.
#  T-PRESERVING: all construction literals derive from the endpoint/template (zero/one/oftype/similar).
#  @node(logdet(chol_metric)) preserved. Every hot helper is an expression or captured sibling method whose
#  primitive reads/RNG effects are visible in MethodIR; the production NUTS source needs no \`@rk_*\` declaration.
#
#  PINNED STRUCTURAL-COPY OWNERSHIP POLICY (\`deepcopy(init)\` is the STRUCTURAL MARKER):
#   - SHARED BY IDENTITY across init/fwd/bwd: read-only authority inputs pot_f, grad_f, metric, plus the
#     metric-only closure chol_metric and the @node(logdet(chol_metric)) value (one slot). pot_f is the
#     authored alternative pot producer, retained by identity even when its recipe is unselected.
#   - OWNED/DISTINCT per endpoint: integrator-written pos, mom + endpoint closures/caches pot, dpot_dpos,
#     dkin_dmom, kin, ham, dham_dpos, dham_dmom (aliased projections collapse to one physical slot).
#
# STAGE: FINAL integration-input source surface for syntax cherry-pick + POC compile. CONSTRUCTION happens on
# the factory/effects substrate (@kernel source-capture + built-in primitive authority + nuts!! execution seam). NO
# execution/parity/0-B/perf claim here; docs not sourced. Structural verification + lexical-shadowing inventory
# via nuts_authoring_shadowing_gate.jl; executable certification via nuts_acceptance_harness.jl (c83, held).
using ReactiveKernels
using ReactiveKernelMethods: @kernel, copy!!
using ReactiveKernelMethods
using LinearAlgebra, LogExpFunctions, Random

# ---- cold module helpers (construction only) — T-derived, no Int→Float64 ------------------------------
fillf(f::Function, value, n::Int) = [f(value) for _ in 1:n]
# Built-in RNG/effect primitives used by refresh_momentum!!: Random.randn! (ordered RNG, rng arg 1, writes/
# result-aliases dest arg 2), LinearAlgebra.lmul! (reads matrix+dest, writes/aliases dest arg 2). Each
# accept/reject branch below directly exposes the exact built-in ordered Random.randexp(rng) authority.

# T-derived tree/proposal buffers from the phasepoint/template arrays (zero/similar), sentinel via oftype(ham).
trajectory(bwd, fwd) = (; bwd, fwd)
trajectory(v::AbstractVector) = trajectory(zero(v), zero(v))
mv(mom, dham_dmom) = (; mom, dham_dmom)
mv(v::AbstractVector) = mv(zero(v), zero(v))
tree(phasepoint) = (; log_weight = fill(oftype(phasepoint.ham, -Inf), 2),
                      bwd = mv(phasepoint.pos), bwd_fwd = mv(phasepoint.pos), summed_mom = trajectory(phasepoint.pos))

# step_f resolves to the RK-registered leapfrog! token with a bound stepsize source (form A). stats_f resolves
# to the registered nuts_stats! kernel (a concrete zero-allocation callback, NOT nothing).
example_step_binding(stepsize) = partial(leapfrog!; stepsize = stepsize)
example_nuts_binding(init, stepsize) =
    nuts_state(init; step_f = partial(leapfrog!; stepsize), stats_f = nuts_stats!)

# ---- euclidean_phasepoint — pot_f + grad_f are ALTERNATIVE producers of pot; @node preserved -------------
# \`pot_f\` is the authored alternative potential producer (restored per user directive
# 2026-08-27T10:18:56 — its earlier removal was an unauthorized simplification). It is a
# SHARED-BY-IDENTITY read-only authority, retained by identity even when the planner selects
# \`grad_f\` (which produces pot as a byproduct of the needed dpot); the two \`pot\`-producing
# recipes below are alternative producers, plan-resolved (see src/kernel_lowering.jl).
@kernel euclidean_phasepoint(pot_f, grad_f, metric, pos, mom) = begin
    pot = pot_f(pos)                             # pot_f: authored alternative producer of pot (kept by identity)
    @recipe (pot, dpot_dpos) = grad_f(pos)       # grad_f also produces pot (+dpot); factory binds grad_f=pgrad!(g,x)
    chol_metric = cholesky(metric)
    dkin_dmom = chol_metric \\ mom
    kin = oftype(pot, 0.5) * (@node(logdet(chol_metric)) + dot(mom, dkin_dmom))   # typed 1/2 (no Float64 promotion)
    ham = pot + kin
    dham_dpos = dpot_dpos
    dham_dmom = dkin_dmom
end

# ---- FORM A: leapfrog! — RK-authored FREE @kernel with visible ordered effects -----------------------
@kernel leapfrog!(phasepoint; stepsize) = begin
    @. phasepoint.mom -= oftype(stepsize, 0.5) * stepsize * phasepoint.dham_dpos   # typed half-step
    @. phasepoint.pos +=                       stepsize * phasepoint.dham_dmom
    @. phasepoint.mom -= oftype(stepsize, 0.5) * stepsize * phasepoint.dham_dpos
end

# ---- FORM A2: refresh_momentum!! — RK-authored FREE @kernel; SOURCE MUTATION ONLY ---------------------
# mom ~ N(0, metric) = L·z (L = chol_metric.L). The two writes are the whole kernel; dkin_dmom/dham_dmom/kin/
# ham are INVALIDATED by the mom write and recomputed by the scheduler on next read; dpot_dpos/dham_dpos stay
# current. No author cache writes, no @node reference (shared chol/@node stays current, metric unchanged).
@kernel refresh_momentum!!(phasepoint; rng) = begin
    Random.randn!(rng, phasepoint.mom)
    LinearAlgebra.lmul!(phasepoint.chol_metric.L, phasepoint.mom)
    return phasepoint
end

# ---- reset/proposal restore via the RK-CORE registered structural strong-update \`copy!!(dest, src)\`
# (result === dest): copies the COMPLETE OWNED authoritative closure from src into dest&#39;s EXISTING buffers,
# preserves destination object/buffer identity, transfers source currentness, leaves SHARED authority slots
# UNTOUCHED, collapses aliased
# projections to ONE physical copy, rejects incompatible shape/type/shared-authority identity.
#   SHARED-BY-IDENTITY (untouched by copy!!): pot_f, grad_f, metric, chol_metric + @node(logdet(chol_metric)). A
#     metric mutation updates the ONE shared authority + its chol/@node closure EXACTLY once.
#   OWNED/DISTINCT (what copy!! moves): pos, mom + pot, dpot_dpos, dkin_dmom, kin, ham, dham_dpos, dham_dmom
#     (aliased projections collapse to one physical copy). deepcopy(init) is the STRUCTURAL MARKER.

# ---- adaptation.jl: registered zero-allocation stats callback over compiler-owned diagnostics state --------
# collectstats!(__self__) calls stats_f(__self__) ONCE per leaf (from start! at depth==1). nuts_stats!
# increments the owned n_steps (independent of pgrad + leapfrog body marker) and records running acceptance.
@kernel nuts_stats!(state) = begin
    state.n_steps += 1
    state.acceptance_rate = (one(state.dham) - one(state.dham) / state.n_steps) * state.acceptance_rate +
                            (one(state.dham) / state.n_steps) *
                            (state.dham &gt;= zero(state.dham) ? one(state.dham) : exp(state.dham))
    return state
end

# ---- nuts.jl: nuts_state — FORM B: implicit-field; NO Ref; explicit init/fwd/bwd; two-direct-branch ---
# direction (concrete endpoint \`ep\` threaded); runtime rng; visible reset!/copy!! strong-updates; owned
# diagnostics (n_steps/reached_depth/acceptance_rate) updated by the registered stats_f.
@kernel nuts_state(init; step_f, max_depth = 10, min_dham = oftype(init.ham, -1000), stats_f = nothing) = begin
    gofwd = true
    may_sample = true
    may_continue = true
    fwd = deepcopy(init)                 # explicit FIXED physical owned endpoints (structural copies)
    bwd = deepcopy(init)
    trees = fillf(tree, init, max_depth + 1)
    proposals = fillf(deepcopy, init, max_depth + 2)
    dham = zero(init.ham)
    diverged = !(dham &gt;= min_dham)        # authored ONCE as the derived recipe (never written imperatively)
    n_steps = 0                           # owned diagnostics (compiler-owned storage), reset per transition
    reached_depth = 0
    acceptance_rate = zero(init.ham)

    # The remaining hot helper is a captured sibling method whose complete primitive body is part of
    # MethodIR/native ProgramT.  RNG draws stay directly at their consuming branches, and the explicit
    # reductions in finish! replace the former opaque \`dot\` + lazy \`broadcasted(+)\` helpers.  They preserve
    # the real-valued NUTS criterion, while—as the fixture header states—the scalar reduction is not a
    # bitwise BLAS-dot target.
    finiteorneginf(x) = begin
        result = (x - x == zero(x)) ? x : -(one(x) / zero(x))
        result
    end
    reset!() = begin
        gofwd = true
        may_sample = true
        may_continue = true
        dham = zero(init.ham)             # write dham ONLY; \`diverged\` is the derived recipe (recomputed)
        n_steps = 0
        reached_depth = 0
        acceptance_rate = zero(init.ham)
        copy!!(fwd, init)                 # registered owned-copy (visible)
        copy!!(bwd, init)
        # FAITHFUL RESET: source liveness establishes that the trajectory OVERWRITES every reached tree buffer
        # and every reached proposal before any read; the committed stale-poison D1–D5 battery verifies the
        # censused paths in test_kernel_nuts.jl (the eager-vs-minimal perf A/B is measured EXTERNALLY, not
        # asserted here). Therefore clearing
        # all trees + copying all proposals each transition is dead, O(max_depth) work. Seed ONLY the live-on-
        # entry slots: fwd/bwd (start endpoints) and proposals[1]/proposals[end] (the sample fallbacks read when
        # the sampler takes few/zero steps). trees[1].log_weight is seeded by step! before its first read.
        copy!!(proposals[1], init)
        copy!!(proposals[length(proposals)], init)
    end
    collectstats!() = isnothing(stats_f) || stats_f(__self__)
    logadvanceprob(depth) = trees[depth-1].log_weight[1] - trees[depth].log_weight[1]
    swapproposal!(i, j = length(proposals)) = begin
        proposals[i], proposals[j] = proposals[j], proposals[i]
    end

    step!(rng) = begin
        reset!(__self__)
        gofwd ? (@. bwd.mom *= -1) : (@. fwd.mom *= -1)        # two direct branches; concrete backward
        trees[1].log_weight[1] = zero(init.ham)
        for depth in 1:max_depth
            reached_depth = depth
            rand(rng, Bool) &amp;&amp; flip!(__self__, depth)
            gofwd ? finish!(__self__, fwd, depth, rng) : finish!(__self__, bwd, depth, rng)
            may_sample || break
            ((trees[depth].log_weight[1] - trees[depth].log_weight[2]) &gt;
                zero(trees[depth].log_weight[1] - trees[depth].log_weight[2]) ? true :
                -Random.randexp(rng) &lt; (trees[depth].log_weight[1] - trees[depth].log_weight[2])) &amp;&amp;
                swapproposal!(__self__, depth)
            may_continue || break
        end
        copy!!(init, proposals[end])                          # registered owned-copy (visible)
    end
    flip!(depth) = if depth &gt; 1
        gofwd = !gofwd
        gofwd ? flip_neg!(__self__, bwd, depth) : flip_neg!(__self__, fwd, depth)   # concrete backward
    end
    flip_neg!(ep, depth) = begin
        tree = trees[depth]
        @. tree.bwd.mom = -ep.mom
        @. tree.bwd.dham_dmom = -ep.dham_dmom
        @. tree.summed_mom.fwd *= -1
    end
    finish!(ep, depth, rng) = begin
        tree = trees[depth]
        suptree = trees[depth+1]
        tree.log_weight[2] = tree.log_weight[1]
        if depth == 1
            @. suptree.bwd.mom = ep.mom                        # tree-data copies as visible broadcasts
            @. suptree.bwd.dham_dmom = ep.dham_dmom
        else
            @. suptree.bwd.mom = tree.bwd.mom
            @. suptree.bwd.dham_dmom = tree.bwd.dham_dmom
            @. tree.bwd_fwd.mom = ep.mom
            @. tree.bwd_fwd.dham_dmom = ep.dham_dmom
            @. tree.summed_mom.bwd = tree.summed_mom.fwd
        end
        start!(__self__, ep, depth, rng)
        may_continue || return may_sample = false
        suptree.log_weight[1] = logaddexp(tree.log_weight[1], tree.log_weight[2])
        if depth == 1
            @. suptree.summed_mom.fwd = suptree.bwd.mom + ep.mom

            # Seed from the already-typed scalar diagnostic, not an array element: zero-length vector
            # inputs retain Julia&#39;s ordinary empty-reduction value and never acquire an implicit [1] read.
            backward_dot = zero(dham)
            forward_dot = zero(dham)
            for i in 1:length(suptree.summed_mom.fwd)
                backward_dot += suptree.summed_mom.fwd[i] * suptree.bwd.dham_dmom[i]
                forward_dot += suptree.summed_mom.fwd[i] * ep.dham_dmom[i]
            end
            may_continue = backward_dot &gt; zero(backward_dot) &amp;&amp; forward_dot &gt; zero(forward_dot)
        else
            @. suptree.summed_mom.fwd = tree.summed_mom.bwd + tree.summed_mom.fwd
            base_backward_dot = zero(dham)
            base_forward_dot = zero(dham)
            sum1_backward_dot = zero(dham)
            sum1_forward_dot = zero(dham)
            sum2_backward_dot = zero(dham)
            sum2_forward_dot = zero(dham)
            for i in 1:length(suptree.summed_mom.fwd)
                base_backward_dot += suptree.summed_mom.fwd[i] * suptree.bwd.dham_dmom[i]
                base_forward_dot += suptree.summed_mom.fwd[i] * ep.dham_dmom[i]
                sum1_backward_dot += (tree.summed_mom.bwd[i] + tree.bwd.mom[i]) * suptree.bwd.dham_dmom[i]
                sum1_forward_dot += (tree.summed_mom.bwd[i] + tree.bwd.mom[i]) * tree.bwd.dham_dmom[i]
                sum2_backward_dot += (tree.bwd_fwd.mom[i] + tree.summed_mom.fwd[i]) * tree.bwd_fwd.dham_dmom[i]
                sum2_forward_dot += (tree.bwd_fwd.mom[i] + tree.summed_mom.fwd[i]) * ep.dham_dmom[i]
            end
            may_continue = (
                base_backward_dot &gt; zero(base_backward_dot) &amp;&amp;
                base_forward_dot &gt; zero(base_forward_dot) &amp;&amp;
                sum1_backward_dot &gt; zero(sum1_backward_dot) &amp;&amp;
                sum1_forward_dot &gt; zero(sum1_forward_dot) &amp;&amp;
                sum2_backward_dot &gt; zero(sum2_backward_dot) &amp;&amp;
                sum2_forward_dot &gt; zero(sum2_forward_dot)
            )
        end
    end
    start!(ep, depth, rng) = if depth == 1
        step_f(ep)                                             # registered leapfrog! token, concrete ep
        raw_dham = init.ham - ep.ham
        dham = finiteorneginf(__self__, raw_dham)
        collectstats!(__self__)                                # registered stats_f increments n_steps (per leaf)
        diverged &amp;&amp; return may_continue = false
        trees[1].log_weight[1] = dham
        copy!!(proposals[1], ep)
    else
        start!(__self__, ep, depth - 1, rng)
        may_continue || return may_sample = false
        swapproposal!(__self__, depth - 1, depth)
        finish!(__self__, ep, depth - 1, rng)
        if may_sample
            if (trees[depth - 1].log_weight[1] - trees[depth].log_weight[1]) &gt;
                    zero(trees[depth - 1].log_weight[1] - trees[depth].log_weight[1]) ? true :
                    -Random.randexp(rng) &lt; (trees[depth - 1].log_weight[1] - trees[depth].log_weight[1])
                swapproposal!(__self__, depth - 1, depth)
            end
        end
    end
end

# ---- FORM C: public compiled entry — refresh momentum on owned init, mutate state, return SAME object -----
@kernel nuts!!(state; rng) = begin
    refresh_momentum!!(state.init; rng)   # source momentum refresh on the owned init phasepoint, BEFORE step!
    step!(state, rng)                     # threads runtime rng; mutates compiler-owned concrete state
    return state
end

# ---- adaptation.jl: dual_averaging_state (m/H/mu + fit!(x)) — implicit-field; source-typed defaults --------
@kernel dual_averaging_state(init; target = oftype(init, .8), regularization_scale = oftype(init, .05),
                             relaxation_exponent = oftype(init, .75), offset = oftype(init, 10)) = begin
    m = one(init)
    H = zero(init)
    mu = log(oftype(init, 10)) + log(init)
    log_current = mu - sqrt(m) / regularization_scale * H
    log_final = zero(init)
    current = exp(log_current)
    final = exp(log_final)
    fit!(x) = begin
        m += 1
        H += (target - x - H) / (m + offset)
        log_final += m^(-relaxation_exponent) * (log_current - log_final)
    end
end

# ---- adaptation.jl: welford_var (n/mean/var + step!(x; dn)) — template vector, T-derived -------------------
@kernel welford_var(template::AbstractVector) = begin
    n = zero(eltype(template))
    mean = zero(template)
    var = zero(template)
    step!(x::AbstractVector; dn = one(n)) = begin
        n += dn
        w = dn / n
        # Keep the adaptation recurrence self-contained in the sanctioned Base arithmetic surface.  In
        # particular this method must not depend on an author-declared effect helper merely to tell the
        # compiler the helper&#39;s arity/result domain: both smoothing operations are the ordinary affine
        # formula, visible in the captured MethodIR.
        @. var = (one(w) - w) * var + w * (x - ((one(w) - w) * mean + w * x)) * (x - mean)
        @. mean = (one(w) - w) * mean + w * x
    end
    step!(x::AbstractMatrix; kwargs...) = for xi in eachcol(x)
        step!(__self__, xi; kwargs...)
    end
end
</code></pre></details><h2 id="Letting-the-method-take-the-gradient" tabindex="-1">Letting the method take the gradient <a class="header-anchor" href="#Letting-the-method-take-the-gradient" aria-label="Permalink to “Letting the method take the gradient”">​</a></h2><p>The following kernel returns the standard Gaussian log density up to a constant.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">using</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> ReactiveKernelMethods</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">using</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> ReactiveKernels</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> @kernel</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">using</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> DifferentiationInterface</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> AutoEnzyme</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> Enzyme</span></span></code></pre></div><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> unit_density</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    log_posterior </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> -</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">sum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(abs2, position) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_posterior</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>Pass it by keyword with the backend that differentiates it. The call computes the initial value and gradient and returns both at the retained position.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> hamiltonian_monte_carlo</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; logdensity</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">unit_density, ad_backend</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">AutoEnzyme</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    position</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">], step_size</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.125</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, n_steps</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, momentum</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.375</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">], uniform</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">draw </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> run!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(step)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">draw</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position, draw</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity, draw</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">gradient</span></span></code></pre></div><p>For a kernel with a second input, pass the data as <code>control</code>, as in <a href="/ReactiveKernelMethods.jl/dev/samplers/nuts#A-model-kernel-and-its-data">the NUTS regression</a>. The L-BFGS, finite start, Pathfinder and MCLMC builders take these same keywords. A joint target with its own gradient still goes before the semicolon in <code>hamiltonian_monte_carlo</code>.</p><h2 id="Three-steps-on-a-Gaussian" tabindex="-1">Three steps on a Gaussian <a class="header-anchor" href="#Three-steps-on-a-Gaussian" aria-label="Permalink to “Three steps on a Gaussian”">​</a></h2>`,10),i(`p`,null,[o[51]||=r(`Use the target `,-1),i(`mjx-container`,M,[(a(),t(`svg`,N,[...o[46]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\ell(q)=-q^\\mathsf{T}q/2"><g data-mml-node="mi" data-latex="\\ell"><path data-c="2113" d="M317 392C371 473 398 551 398 624C398 678 377 705 336 705C297 705 260 676 223 617C200 580 182 547 169 517C117 398 91 284 91 176L17 104C13 99 11 95 11 92C11 81 16 75 27 75C31 75 53 95 94 135C108 37 146-12 207-12C244-12 289 11 341 58C357 72 365 82 365 88C365 99 360 104 349 104C346 104 341 101 334 94C282 43 240 18 209 18C172 18 153 59 153 142C153 202 152 195 178 221C227 270 274 327 317 392M337 675C357 675 367 659 367 628C367 521 300 396 165 252C179 331 229 515 262 585C291 645 316 675 337 675Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(417,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="mi" data-latex="q" transform="translate(806,0)"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mo" data-latex=")" transform="translate(1258,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g></g></g>`,1)]])),o[49]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,P,[...o[47]||=[i(`g`,{stroke:`currentColor`,fill:`currentColor`,"stroke-width":`0`,transform:`scale(1,-1)`},[i(`g`,{"data-mml-node":`math`,"data-latex":`\\ell(q)=-q^\\mathsf{T}q/2`},[i(`g`,{"data-mml-node":`mo`,"data-latex":`=`},[i(`path`,{"data-c":`3D`,d:`M698 367L80 367C64 367 56 359 56 344C56 329 64 321 80 321L698 321C714 321 722 329 722 344C722 356 711 367 698 367M698 179L80 179C64 179 56 171 56 156C56 141 64 133 80 133L698 133C714 133 722 141 722 156C722 169 711 179 698 179Z`})])])],-1)]])),o[50]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,F,[...o[48]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\ell(q)=-q^\\mathsf{T}q/2"><g data-mml-node="mo" data-latex="-"><path data-c="2212" d="M698 270L80 270C64 270 56 263 56 250C56 237 64 230 80 230L698 230C714 230 722 237 722 250C722 262 710 270 698 270Z"></path></g><g data-mml-node="msup" data-latex="q^\\mathsf{T}" transform="translate(778,0)"><g data-mml-node="mi" data-latex="q"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="TeXAtom" transform="translate(535.3,363) scale(0.707)" data-latex="\\mathsf{T}" data-mjx-texclass="ORD"><g data-mml-node="mi" data-latex="T"><path data-c="1D5B3" d="M644 616L644 688L36 688L36 616L190 616C198 617 204 617 208 617L293 617L293 0L388 0L388 617L472 617C476 617 482 617 490 616Z"></path></g></g></g><g data-mml-node="mi" data-latex="q" transform="translate(1844.8,0)"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mo" data-latex="/" transform="translate(2296.8,0)"><path data-c="2F" d="M444 718C445 720 445 723 445 726C445 742 437 750 421 750C410 750 403 745 399 734L57-218C56-220 56-223 56-226C56-242 64-250 80-250C91-250 98-245 102-234Z"></path></g><g data-mml-node="mn" data-latex="2" transform="translate(2796.8,0)"><path data-c="32" d="M237 666C186 666 143 648 106 612C69 576 50 534 50 483C50 449 75 424 106 424C136 424 161 450 161 480C161 513 137 536 105 536C102 536 100 536 98 535C117 584 161 627 224 627C306 627 352 556 352 470C352 403 318 331 250 255L62 43C49 28 50 29 50 0L421 0L450 180L417 180C409 129 402 100 396 91C391 86 361 84 306 84L139 84L236 179C304 243 390 312 419 365C439 400 449 435 449 470C449 588 357 666 237 666Z"></path></g></g></g>`,1)]]))]),o[52]||=r(`, initial position `,-1),o[53]||=i(`code`,null,`[0.25, -0.5]`,-1),o[54]||=r(`, supplied momentum `,-1),o[55]||=i(`code`,null,`[0.5, 0.375]`,-1),o[56]||=r(`, identity mass and cached density and gradient. Take three steps of size `,-1),o[57]||=i(`code`,null,`0.125`,-1),o[58]||=r(` and use an acceptance uniform of `,-1),o[59]||=i(`code`,null,`0.2`,-1),o[60]||=r(`.`,-1)]),i(`table`,I,[o[70]||=i(`thead`,null,[i(`tr`,null,[i(`th`,null,`Quantity`),i(`th`,null,`Julia and JAX`)])],-1),i(`tbody`,null,[o[66]||=i(`tr`,null,[i(`td`,null,`Returned position`),i(`td`,null,[i(`code`,null,`[0.4162135124, -0.3275022507]`)])],-1),o[67]||=i(`tr`,null,[i(`td`,null,`Gradient there`),i(`td`,null,[i(`code`,null,`[-0.4162135124, 0.3275022507]`)])],-1),i(`tr`,null,[i(`td`,null,[o[64]||=r(`Energy change `,-1),i(`mjx-container`,L,[(a(),t(`svg`,R,[...o[61]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="H_\\text{proposed}-H_\\text{initial}"><g data-mml-node="msub" data-latex="H_\\text{proposed}"><g data-mml-node="mi" data-latex="H"><path data-c="1D43B" d="M881 668C881 678 875 683 863 683L736 680L609 683C593 683 586 674 586 659C586 652 589 647 594 646C604 645 612 644 617 644C648 643 665 641 670 640C675 639 678 636 678 631C677 628 676 622 674 613L615 375L321 375L379 602C384 623 393 636 406 641C413 643 430 644 458 644C485 644 496 644 496 668C496 678 490 683 478 683L351 680L223 683C207 683 200 674 200 659C200 652 203 647 209 646C219 645 227 644 232 644C263 643 281 641 286 640C291 639 293 636 293 631C293 629 292 623 289 613L156 82C151 60 141 47 126 42C119 40 101 39 70 39C48 39 39 37 39 15C39 5 45 0 57 0L183 3L246 2C257 2 299 0 310 0C326 0 334 8 334 24C334 34 323 39 302 39C262 39 242 43 242 52C242 52 243 55 245 68L312 336L605 336L538 68C535 53 523 43 503 40C498 39 481 39 452 39C433 39 424 31 424 15C424 5 430 0 442 0L568 3L631 2C642 2 683 0 696 0C712 0 720 8 720 24C720 34 709 39 688 39C647 39 627 43 627 52C627 52 628 55 630 68L764 602C769 623 778 636 791 641C797 643 814 644 843 644C869 644 881 644 881 668Z"></path></g><g data-mml-node="mtext" transform="translate(864,-150) scale(0.707)" data-latex="\\text{proposed}"><path data-c="70" d="M298-13C360-13 413 9 456 54C499 99 521 152 521 215C521 276 501 328 462 372C421 419 371 442 311 442C260 442 216 422 178 383L178 442L28 431L28 393C65 393 87 391 94 386C101 381 105 368 105 347L105-115C105-134 101-146 94-150C87-154 65-155 28-155L28-194L142-191L257-194L257-155C220-155 199-154 192-150C185-146 181-134 181-115L181 44C203 13 246-13 298-13M304 409C345 409 377 386 402 340C421 301 431 260 431 215C431 168 420 125 398 86C372 39 337 16 294 16C252 16 219 36 194 75C185 88 181 101 181 114L181 333C210 384 251 409 304 409Z"></path><path data-c="72" d="M364 378C364 417 327 442 288 442C237 442 198 412 172 351L172 442L28 431L28 393C63 393 84 390 92 384C100 378 104 365 104 342L104 79C104 60 101 48 94 44C87 40 65 38 28 38L28 0L143 3C185 4 228 3 271 0L271 38L247 38C214 38 193 41 186 46C179 51 176 63 176 81L176 232C176 275 184 314 199 347C219 390 248 412 287 413C277 403 272 391 272 377C272 346 287 331 318 331C345 331 364 352 364 378Z" transform="translate(556,0)"></path><path data-c="6F" d="M249-11C311-11 363 11 406 55C449 99 471 152 471 214C471 277 450 332 408 378C366 424 313 448 250 448C187 448 135 424 92 378C49 332 28 277 28 214C28 152 49 99 92 55C135 11 188-11 249-11M250 21C202 21 166 42 141 85C125 113 117 159 117 222C117 283 125 327 140 355C164 398 200 419 249 419C296 419 332 398 357 357C374 329 382 284 382 222C382 106 348 21 250 21Z" transform="translate(948,0)"></path><path data-c="70" d="M298-13C360-13 413 9 456 54C499 99 521 152 521 215C521 276 501 328 462 372C421 419 371 442 311 442C260 442 216 422 178 383L178 442L28 431L28 393C65 393 87 391 94 386C101 381 105 368 105 347L105-115C105-134 101-146 94-150C87-154 65-155 28-155L28-194L142-191L257-194L257-155C220-155 199-154 192-150C185-146 181-134 181-115L181 44C203 13 246-13 298-13M304 409C345 409 377 386 402 340C421 301 431 260 431 215C431 168 420 125 398 86C372 39 337 16 294 16C252 16 219 36 194 75C185 88 181 101 181 114L181 333C210 384 251 409 304 409Z" transform="translate(1448,0)"></path><path data-c="6F" d="M249-11C311-11 363 11 406 55C449 99 471 152 471 214C471 277 450 332 408 378C366 424 313 448 250 448C187 448 135 424 92 378C49 332 28 277 28 214C28 152 49 99 92 55C135 11 188-11 249-11M250 21C202 21 166 42 141 85C125 113 117 159 117 222C117 283 125 327 140 355C164 398 200 419 249 419C296 419 332 398 357 357C374 329 382 284 382 222C382 106 348 21 250 21Z" transform="translate(2004,0)"></path><path data-c="73" d="M360 130C360 206 308 254 205 274C158 283 128 294 112 305C96 316 88 332 88 351C88 398 123 421 193 421C261 421 298 383 303 306C304 298 309 294 319 294C330 294 336 303 336 321L336 420C336 439 331 448 321 448C310 448 295 430 285 422C260 439 229 448 193 448C104 448 33 408 33 323C33 289 47 260 76 237C111 208 144 202 207 191C272 178 305 149 305 104C305 47 270 18 199 18C130 18 86 64 67 155C64 168 59 175 50 175C39 175 33 165 33 146L33 17C33-2 38-11 48-11C51-11 56-8 64-1C82 15 74 12 92 30C121 3 157-11 199-11C294-11 360 38 360 130Z" transform="translate(2504,0)"></path><path data-c="65" d="M415 251C415 366 348 448 236 448C176 448 126 425 85 378C47 334 28 281 28 220C28 157 49 104 91 58C133 12 185-11 247-11C304-11 348 9 378 48C403 81 415 105 415 121C415 131 409 136 398 136C390 136 385 131 382 120C360 54 317 21 253 21C208 21 173 42 146 85C127 116 118 163 117 227L387 227C409 227 415 229 415 251M326 349C337 316 342 284 342 255L118 255C121 321 138 366 168 389C193 409 215 419 236 419C281 419 311 396 326 349Z" transform="translate(2898,0)"></path><path data-c="64" d="M374-11L527 0L527 38C491 38 470 40 462 46C454 52 450 67 450 90L450 694L301 683L301 645C336 645 358 642 366 636C374 630 377 616 377 593L377 390C345 427 305 445 257 445C195 445 142 423 99 378C56 333 34 279 34 216C34 155 54 102 95 57C136 12 186-11 247-11C298-11 341 8 374 47M261 415C304 415 339 396 364 358C371 347 374 336 374 323L374 121C374 108 371 97 364 86C336 41 298 19 251 19C210 19 177 39 151 80C133 110 124 155 124 215C124 324 161 415 261 415Z" transform="translate(3342,0)"></path></g></g></g></g>`,1)]])),o[63]||=i(`mjx-break`,{size:`3`},`\xA0`,-1),(a(),t(`svg`,z,[...o[62]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="H_\\text{proposed}-H_\\text{initial}"><g data-mml-node="mo" data-latex="-"><path data-c="2212" d="M698 270L80 270C64 270 56 263 56 250C56 237 64 230 80 230L698 230C714 230 722 237 722 250C722 262 710 270 698 270Z"></path></g><g data-mml-node="msub" data-latex="H_\\text{initial}" transform="translate(1000.2,0)"><g data-mml-node="mi" data-latex="H"><path data-c="1D43B" d="M881 668C881 678 875 683 863 683L736 680L609 683C593 683 586 674 586 659C586 652 589 647 594 646C604 645 612 644 617 644C648 643 665 641 670 640C675 639 678 636 678 631C677 628 676 622 674 613L615 375L321 375L379 602C384 623 393 636 406 641C413 643 430 644 458 644C485 644 496 644 496 668C496 678 490 683 478 683L351 680L223 683C207 683 200 674 200 659C200 652 203 647 209 646C219 645 227 644 232 644C263 643 281 641 286 640C291 639 293 636 293 631C293 629 292 623 289 613L156 82C151 60 141 47 126 42C119 40 101 39 70 39C48 39 39 37 39 15C39 5 45 0 57 0L183 3L246 2C257 2 299 0 310 0C326 0 334 8 334 24C334 34 323 39 302 39C262 39 242 43 242 52C242 52 243 55 245 68L312 336L605 336L538 68C535 53 523 43 503 40C498 39 481 39 452 39C433 39 424 31 424 15C424 5 430 0 442 0L568 3L631 2C642 2 683 0 696 0C712 0 720 8 720 24C720 34 709 39 688 39C647 39 627 43 627 52C627 52 628 55 630 68L764 602C769 623 778 636 791 641C797 643 814 644 843 644C869 644 881 644 881 668Z"></path></g><g data-mml-node="mtext" transform="translate(864,-150) scale(0.707)" data-latex="\\text{initial}"><path data-c="69" d="M194 601C194 631 169 657 139 657C109 657 83 631 83 601C83 571 108 544 138 544C169 544 194 570 194 601M143 3L247 0L247 39C214 39 194 41 188 45C182 49 180 60 180 78L180 445L37 433L37 395C70 395 91 392 98 387C105 382 108 368 108 345L108 79C108 60 105 48 98 44C91 40 69 39 33 39L33 0Z"></path><path data-c="6E" d="M314 413C359 413 382 378 382 307L382 79C382 60 379 48 372 44C365 40 343 38 306 38L306 0L421 3L535 0L535 38C503 38 482 39 472 42C462 45 458 52 458 64L458 251C458 298 457 331 454 350C444 411 399 442 320 442C257 442 210 412 179 352L179 442L32 431L32 393C68 393 90 390 98 384C106 378 109 365 109 342L109 79C109 60 105 48 98 44C91 40 69 38 32 38L32 0L147 3L261 0L261 38C224 38 203 40 196 44C189 48 185 60 185 79L185 259C185 340 236 413 314 413Z" transform="translate(278,0)"></path><path data-c="69" d="M194 601C194 631 169 657 139 657C109 657 83 631 83 601C83 571 108 544 138 544C169 544 194 570 194 601M143 3L247 0L247 39C214 39 194 41 188 45C182 49 180 60 180 78L180 445L37 433L37 395C70 395 91 392 98 387C105 382 108 368 108 345L108 79C108 60 105 48 98 44C91 40 69 39 33 39L33 0Z" transform="translate(834,0)"></path><path data-c="74" d="M332 126L332 186L300 186L300 128C300 78 282 22 238 22C197 22 177 56 177 124L177 395L316 395L316 433L177 433L177 615L145 615C144 582 141 553 134 527C117 461 78 427 19 424L19 395L102 395L102 126C102 67 120 29 155 10C182-4 207-11 232-11C298-11 332 55 332 126Z" transform="translate(1112,0)"></path><path data-c="69" d="M194 601C194 631 169 657 139 657C109 657 83 631 83 601C83 571 108 544 138 544C169 544 194 570 194 601M143 3L247 0L247 39C214 39 194 41 188 45C182 49 180 60 180 78L180 445L37 433L37 395C70 395 91 392 98 387C105 382 108 368 108 345L108 79C108 60 105 48 98 44C91 40 69 39 33 39L33 0Z" transform="translate(1501,0)"></path><path data-c="61" d="M483 91L483 150L451 150L451 91C451 52 440 32 419 32C399 32 387 57 387 77L387 274C387 309 383 335 376 353C352 412 283 448 213 448C136 448 60 405 60 333C60 300 77 283 110 283C143 283 159 299 159 332C159 361 144 378 113 381C135 406 168 419 211 419C273 419 311 362 311 297L311 264C233 259 174 247 133 228C66 197 32 154 32 97C32 71 42 49 61 32C93 3 137-11 193-11C252-11 294 14 320 65C327 27 355-6 398-6C451-6 483 36 483 91M200 18C154 18 116 52 116 98C116 191 213 231 311 236L311 141C311 74 267 18 200 18Z" transform="translate(1779,0)"></path><path data-c="6C" d="M144 3L255 0L255 39C219 39 197 40 190 44C183 48 180 60 180 79L180 694L33 683L33 645C68 645 90 642 97 636C104 630 108 616 108 593L108 79C108 60 105 48 98 44C91 40 69 39 33 39L33 0Z" transform="translate(2279,0)"></path></g></g></g></g>`,1)]]))])]),o[65]||=i(`td`,null,[i(`code`,null,`-6.251677321e-5`)],-1)]),o[68]||=i(`tr`,null,[i(`td`,null,`Log acceptance probability`),i(`td`,null,[i(`code`,null,`0.0`)])],-1),o[69]||=i(`tr`,null,[i(`td`,null,`Accepted`),i(`td`,null,[i(`code`,null,`true`)])],-1)])]),o[76]||=e(`<p>The energy fell slightly, so the log acceptance probability is zero and the trajectory is accepted.</p><p>From the package checkout, run the Julia script with <code>julia --project=. examples/samplers/hmc.jl</code>. The JAX script imports the tracked module from <code>generated/samplers/jax</code>.</p><details class="kernel-full-source"><summary>Julia example</summary><a href="/ReactiveKernelMethods.jl/dev/files/examples/samplers/hmc.jl" download="hmc.jl">Download hmc.jl</a><pre tabindex="0" aria-label="hmc.jl"><code>using ReactiveKernelMethods, LinearAlgebra

q = [0.25, -0.5]
draw = [0.5, 0.375]
joint(q, _) = (-dot(q, q) / 2, -q)
sampler = hamiltonian_monte_carlo(joint; position=q, momentum=draw, uniform=0.2,
    step_size=0.125, n_steps=3, cached=joint(q, ()))
native = prepare_julia(sampler)
result = transition!(native)
println(result)
</code></pre></details><details class="kernel-full-source"><summary>JAX example</summary><a href="/ReactiveKernelMethods.jl/dev/files/examples/samplers/hmc.py" download="hmc.py">Download hmc.py</a><pre tabindex="0" aria-label="hmc.py"><code>import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import emitted  # noqa: F401  (import path for the emitted modules)
import jax
import jax.numpy as jnp
import hmc as module

q = jnp.array([0.25, -0.5], dtype=jnp.float64)
draw = jnp.array([0.5, 0.375], dtype=q.dtype)
def joint(q, control):
    return -jnp.dot(q, q) / 2, -q
value, gradient = joint(q, ())
bound = module.bind(value_and_gradient=joint)
args = (q, draw, 0.2, 0.125, 3, jnp.ones_like(q), (), value, gradient)
out = dict(zip(bound.OUTPUTS, jax.jit(bound.transition)(*args)))
for name, result in out.items():
    print(name, result.tolist())
</code></pre></details>`,4)])}]]);export{o as __pageData,B as default};