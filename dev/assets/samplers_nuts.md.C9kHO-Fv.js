import{at as e,it as t,n,tt as r,yt as i}from"./chunks/framework.Dv6LW42v.js";var a=JSON.parse(`{"title":"No-U-Turn Sampler","description":"","frontmatter":{},"headers":[],"relativePath":"samplers/nuts.md","filePath":"samplers/nuts.md","lastUpdated":0}`),o={name:`samplers/nuts.md`},s={class:`mjx-scroll-wrapper`},c={class:`MathJax`,jax:`SVG`,overflow:`linebreak`,display:`true`},l={style:{"vertical-align":`-0.561ex`},xmlns:`http://www.w3.org/2000/svg`,width:`62.758ex`,height:`2.695ex`,role:`img`,focusable:`false`,viewBox:`0 -943.3 27739 1191.3`},u=n(o,[[`render`,function(n,a,o,u,d,f){return i(),t(`div`,null,[a[1]||=e(`<h1 id="No-U-Turn-Sampler" tabindex="-1">No-U-Turn Sampler <a class="header-anchor" href="#No-U-Turn-Sampler" aria-label="Permalink to “No-U-Turn Sampler”">​</a></h1><p>NUTS grows a trajectory by doubling in a sampled direction and chooses a proposal by its trajectory weight. The method is a loop over leapfrog steps without recursion, as NumPyro and BlackJAX run it.</p><h2 id="The-loop-over-leaves" tabindex="-1">The loop over leaves <a class="header-anchor" href="#The-loop-over-leaves" aria-label="Permalink to “The loop over leaves”">​</a></h2><p>Doubling number <code>k</code> adds a new half of <code>2^k</code> states at one end of the trajectory. <code>extend!</code> takes one leapfrog step and joins the new state with the subtrees it completes. A half ends early when a state diverges or a joined run turns.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">step!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">() </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    begin_transition!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">()</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    while</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> expanding</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        begin_doubling!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">()</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> leaf </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">in</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(half_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">            extend!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(leaf)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            (diverged </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> turning) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;&amp;</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> break</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        end</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        finish_doubling!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">()</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    end_transition!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">()</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p><code>src/nuts.jl</code> writes this loop, the choice of the draw and the tape once, in <code>nuts_trajectory</code>. A stopping rule adds what it keeps of a trajectory and when that turns. The state <code>nuts</code> stops as DynamicHMC does. It reads of the phase point <code>z</code> only the position, momentum, velocity, gradient, energy, log density and metric. The metric is constant during a transition. The draw of a new momentum stands beside the phase point as <code>refresh!</code>. The state <code>blackjax_nuts</code> keeps the stopping rule and the arithmetic of BlackJAX and reads the Euclidean metric. None of these names is exported. <code>reactive_nuts_method</code> composes the transition from them, and <code>rule</code> selects the stopping rule.</p><h2 id="Join-the-subtrees-a-state-completes" tabindex="-1">Join the subtrees a state completes <a class="header-anchor" href="#Join-the-subtrees-a-state-completes" aria-label="Permalink to “Join the subtrees a state completes”">​</a></h2><p>The new half is a binary tree over its states in the order of integration. A subtree of <code>2^j</code> states is two neighbouring subtrees of <code>2^(j-1)</code> states, joined. One subtree waits at each height: <code>pending[j + 1]</code> is the one of <code>2^j</code> states. State number <code>leaf</code> of the half completes one subtree for each trailing one bit of <code>leaf</code>. <code>join_pending!</code> makes those joins and leaves the result to wait at the next height.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">join_pending!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(leaf) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    tree </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (; first</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum, last</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum, rho</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum, v_first</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">velocity, v_last</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">velocity)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    height </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    while</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> isodd</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(leaf </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&gt;&gt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> height) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> !</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">turning</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        waiting </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> pending[height </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        tree, turning </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> join</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">moving</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(waiting), tree, height)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        height </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    pending[height </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">] </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> kept</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(tree)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>A run records its two endpoint momenta and the sum of all its momenta. With a dense metric a run waiting for a join also keeps both endpoint velocities, saving a matrix product. A diagonal run computes them as needed. In low-rank NUTS the momentum itself gives the velocity for the turn. The optional <code>keep_velocities=true</code> on a segment under DynamicHMC or Stan keeps another copy of those vectors. A one-step tree omits them.</p><h3 id="Low-rank-momentum" tabindex="-1">Low-rank momentum <a class="header-anchor" href="#Low-rank-momentum" aria-label="Permalink to “Low-rank momentum”">​</a></h3><p>Give a segment, a step-size search or a single leaf a positive diagonal <code>D = inverse_mass</code>, orthonormal active columns <code>U = metric_directions</code> and positive variances <code>S = metric_variances</code>. The factor of the inverse mass and the momentum stored by the tree are</p>`,12),r(`div`,s,[r(`mjx-container`,c,[(i(),t(`svg`,l,[...a[0]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="C = D^{1/2} (I + U (S^{1/2} - I) U^T), \\qquad M^{-1} = CC^T, \\qquad w = C^T p.
"><g data-mml-node="mi" data-latex="C"><path data-c="1D436" d="M148 218C148 346 204 476 267 548C318 607 406 666 505 666C609 666 660 587 660 479C660 470 657 438 657 429C657 420 663 415 676 415C681 415 685 416 688 417C693 424 696 431 698 438L760 691C760 700 755 705 745 705C741 705 735 701 727 692L662 619C623 676 568 705 497 705C442 705 388 692 333 667C222 615 141 533 89 421C63 366 50 310 50 253C50 173 75 108 126 56C177 4 242-22 322-22C401-22 473 7 538 64C565 87 588 115 607 146C634 191 648 222 648 241C648 250 643 255 632 255C623 255 618 251 616 242C595 177 562 125 517 88C460 41 400 17 338 17C218 17 148 98 148 218Z"></path></g><g data-mml-node="mo" data-latex="=" transform="translate(1037.8,0)"><path data-c="3D" d="M698 367L80 367C64 367 56 359 56 344C56 329 64 321 80 321L698 321C714 321 722 329 722 344C722 356 711 367 698 367M698 179L80 179C64 179 56 171 56 156C56 141 64 133 80 133L698 133C714 133 722 141 722 156C722 169 711 179 698 179Z"></path></g><g data-mml-node="msup" data-latex="D^{1/2}" transform="translate(2093.6,0)"><g data-mml-node="mi" data-latex="D"><path data-c="1D437" d="M567 683L235 683C212 683 201 682 201 660C201 649 212 644 234 644C254 644 294 647 294 631C294 629 293 623 290 613L158 82C153 60 143 47 128 42C121 40 103 39 72 39C50 39 40 37 40 16C40 5 51 0 72 0L399 0C467 0 532 20 595 61C702 130 804 265 804 429C804 577 713 683 567 683M710 466C710 353 659 216 607 149C550 76 475 39 381 39L270 39C259 39 252 39 248 40C242 40 239 42 239 45C239 47 241 54 244 67L379 610C388 643 387 644 429 644L535 644C647 644 710 578 710 466Z"></path></g><g data-mml-node="TeXAtom" transform="translate(861,413) scale(0.707)" data-latex="{1/2}" data-mjx-texclass="ORD"><g data-mml-node="mn" data-latex="1"><path data-c="31" d="M269 666C228 624 168 603 89 603L89 564C141 564 184 572 217 588L217 82C217 64 213 52 204 47C195 42 170 39 130 39L95 39L95 0C120 2 174 3 257 3C340 3 394 2 419 0L419 39L384 39C343 39 318 42 310 47C302 52 297 64 297 82L297 636C297 660 295 666 269 666Z"></path></g><g data-mml-node="mo" data-latex="/" transform="translate(500,0)"><path data-c="2F" d="M444 718C445 720 445 723 445 726C445 742 437 750 421 750C410 750 403 745 399 734L57-218C56-220 56-223 56-226C56-242 64-250 80-250C91-250 98-245 102-234Z"></path></g><g data-mml-node="mn" data-latex="2" transform="translate(1000,0)"><path data-c="32" d="M237 666C186 666 143 648 106 612C69 576 50 534 50 483C50 449 75 424 106 424C136 424 161 450 161 480C161 513 137 536 105 536C102 536 100 536 98 535C117 584 161 627 224 627C306 627 352 556 352 470C352 403 318 331 250 255L62 43C49 28 50 29 50 0L421 0L450 180L417 180C409 129 402 100 396 91C391 86 361 84 306 84L139 84L236 179C304 243 390 312 419 365C439 400 449 435 449 470C449 588 357 666 237 666Z"></path></g></g></g><g data-mml-node="mo" data-latex="(" transform="translate(4065.2,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="mi" data-latex="I" transform="translate(4454.2,0)"><path data-c="1D43C" d="M497 667C497 678 491 683 478 683L349 680L218 683C202 684 194 676 194 659C194 649 205 644 226 644C269 644 290 639 290 630C290 625 289 620 288 615L155 82C150 60 140 47 125 42C118 40 100 39 69 39C44 39 34 38 34 15C34 5 40 0 53 0L181 3L313 0C329-1 337 7 337 23C337 39 325 39 303 39C264 39 240 37 240 53C240 58 241 65 244 75L376 602C381 623 391 636 406 641C413 643 431 644 462 644C486 644 497 645 497 667Z"></path></g><g data-mml-node="mo" data-latex="+" transform="translate(5173.4,0)"><path data-c="2B" d="M698 274L413 274L413 559C413 575 405 583 389 583C373 583 365 575 365 559L365 274L80 274C64 274 56 266 56 250C56 234 64 226 80 226L365 226L365-59C365-75 373-83 389-83C405-83 413-75 413-59L413 226L698 226C714 226 722 234 722 250C722 263 711 274 698 274Z"></path></g><g data-mml-node="mi" data-latex="U" transform="translate(6173.7,0)"><path data-c="1D448" d="M642 680C623 680 559 683 540 683C525 683 518 675 518 659C518 650 525 645 539 644C582 644 603 631 603 605C603 599 602 592 600 585L511 232C496 175 467 126 424 84C377 39 325 17 269 17C195 17 152 67 152 141L153 150C153 169 156 191 163 217L259 602C264 623 273 636 286 641C292 643 309 644 338 644C364 644 375 644 375 668C375 678 369 683 358 683L231 680L104 683C88 683 81 674 81 659C81 652 84 647 89 646C99 645 107 644 112 644C143 643 161 641 166 640C171 639 173 636 173 631C173 629 172 622 169 611L74 230C69 211 67 192 67 172C67 57 150-22 265-22C330-22 390 3 445 54C498 102 532 158 548 223L636 574C649 625 677 643 739 644C753 645 760 653 760 668L760 672C757 679 752 683 743 683C724 683 661 680 642 680Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(6933.7,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="msup" data-latex="S^{1/2}" transform="translate(7322.7,0)"><g data-mml-node="mi" data-latex="S"><path data-c="1D446" d="M133 157C133 181 136 201 141 217C141 227 136 232 125 232C120 232 116 230 114 228C109 223 52 8 52-8C52-17 57-22 67-22C72-22 79-17 88-6L133 47C168 1 224-22 300-22C366-22 424 5 476 58C528 111 554 170 554 236C554 283 538 323 505 355C490 368 470 379 445 388C422 393 400 399 378 405L312 423C279 432 254 469 254 509C254 552 271 589 306 621C341 653 380 669 423 669C515 669 561 619 561 520C561 502 557 482 557 465L557 462C560 455 565 451 573 451C582 451 588 459 592 474L645 691C645 700 640 705 630 705C625 705 618 700 609 689L566 637C538 682 491 705 424 705C361 705 304 681 254 634C202 586 176 531 176 468C176 396 223 339 282 323L387 296C441 281 475 262 475 195C475 149 457 108 422 72C387 36 347 17 302 17C204 17 133 60 133 157Z"></path></g><g data-mml-node="TeXAtom" transform="translate(729.6,413) scale(0.707)" data-latex="{1/2}" data-mjx-texclass="ORD"><g data-mml-node="mn" data-latex="1"><path data-c="31" d="M269 666C228 624 168 603 89 603L89 564C141 564 184 572 217 588L217 82C217 64 213 52 204 47C195 42 170 39 130 39L95 39L95 0C120 2 174 3 257 3C340 3 394 2 419 0L419 39L384 39C343 39 318 42 310 47C302 52 297 64 297 82L297 636C297 660 295 666 269 666Z"></path></g><g data-mml-node="mo" data-latex="/" transform="translate(500,0)"><path data-c="2F" d="M444 718C445 720 445 723 445 726C445 742 437 750 421 750C410 750 403 745 399 734L57-218C56-220 56-223 56-226C56-242 64-250 80-250C91-250 98-245 102-234Z"></path></g><g data-mml-node="mn" data-latex="2" transform="translate(1000,0)"><path data-c="32" d="M237 666C186 666 143 648 106 612C69 576 50 534 50 483C50 449 75 424 106 424C136 424 161 450 161 480C161 513 137 536 105 536C102 536 100 536 98 535C117 584 161 627 224 627C306 627 352 556 352 470C352 403 318 331 250 255L62 43C49 28 50 29 50 0L421 0L450 180L417 180C409 129 402 100 396 91C391 86 361 84 306 84L139 84L236 179C304 243 390 312 419 365C439 400 449 435 449 470C449 588 357 666 237 666Z"></path></g></g></g><g data-mml-node="mo" data-latex="-" transform="translate(9385.1,0)"><path data-c="2212" d="M698 270L80 270C64 270 56 263 56 250C56 237 64 230 80 230L698 230C714 230 722 237 722 250C722 262 710 270 698 270Z"></path></g><g data-mml-node="mi" data-latex="I" transform="translate(10385.4,0)"><path data-c="1D43C" d="M497 667C497 678 491 683 478 683L349 680L218 683C202 684 194 676 194 659C194 649 205 644 226 644C269 644 290 639 290 630C290 625 289 620 288 615L155 82C150 60 140 47 125 42C118 40 100 39 69 39C44 39 34 38 34 15C34 5 40 0 53 0L181 3L313 0C329-1 337 7 337 23C337 39 325 39 303 39C264 39 240 37 240 53C240 58 241 65 244 75L376 602C381 623 391 636 406 641C413 643 431 644 462 644C486 644 497 645 497 667Z"></path></g><g data-mml-node="mo" data-latex=")" transform="translate(10882.4,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g><g data-mml-node="msup" data-latex="U^T" transform="translate(11271.4,0)"><g data-mml-node="mi" data-latex="U"><path data-c="1D448" d="M642 680C623 680 559 683 540 683C525 683 518 675 518 659C518 650 525 645 539 644C582 644 603 631 603 605C603 599 602 592 600 585L511 232C496 175 467 126 424 84C377 39 325 17 269 17C195 17 152 67 152 141L153 150C153 169 156 191 163 217L259 602C264 623 273 636 286 641C292 643 309 644 338 644C364 644 375 644 375 668C375 678 369 683 358 683L231 680L104 683C88 683 81 674 81 659C81 652 84 647 89 646C99 645 107 644 112 644C143 643 161 641 166 640C171 639 173 636 173 631C173 629 172 622 169 611L74 230C69 211 67 192 67 172C67 57 150-22 265-22C330-22 390 3 445 54C498 102 532 158 548 223L636 574C649 625 677 643 739 644C753 645 760 653 760 668L760 672C757 679 752 683 743 683C724 683 661 680 642 680Z"></path></g><g data-mml-node="mi" transform="translate(846.9,413) scale(0.707)" data-latex="T"><path data-c="1D447" d="M344 631C344 628 343 621 340 611L208 83C204 68 200 59 197 55C188 44 154 39 94 39C63 39 49 42 49 16C49 5 56 0 69 0C120 0 192 4 235 3L317 2C331 2 386 0 403 0C420 0 428 8 428 24C428 34 416 39 391 39C339 39 309 41 300 46C297 48 295 52 295 58L430 603C433 617 436 626 439 629C443 635 467 638 511 638C566 638 604 634 623 625C642 616 652 595 652 561C652 543 649 517 644 483C642 475 641 469 641 464C641 453 646 447 657 447C666 447 672 456 675 473L702 645C703 650 704 656 704 662C704 672 694 677 673 677L125 677C99 677 97 674 89 655L30 481C27 472 25 466 24 462C24 452 29 447 40 447C48 447 55 455 60 470C85 543 110 588 133 607C159 628 209 638 282 638L321 638C332 638 344 639 344 631Z"></path></g></g><g data-mml-node="mo" data-latex=")" transform="translate(12666,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g><g data-mml-node="mo" data-latex="," transform="translate(13055,0)"><path data-c="2C" d="M139 106C107 106 86 82 86 50C86 20 109-5 139-5C153-5 165-1 174 8L175 0C175-63 154-117 112-160C105-168 101-174 101-178C101-188 105-193 114-193C123-193 135-181 152-158C186-110 203-57 203 0C203 53 185 106 139 106Z"></path></g><g data-mml-node="mspace" data-latex="\\qquad" transform="translate(13333,0)"></g><g data-mml-node="msup" data-latex="M^{-1}" transform="translate(15499.7,0)"><g data-mml-node="mi" data-latex="M"><path data-c="1D440" d="M594 16C594 5 600 0 613 0L736 3C759 4 840 0 859 0C874 0 882 8 882 24C882 34 872 39 851 39C810 39 790 43 790 52C790 55 792 62 795 75L927 602C932 623 942 636 955 641C961 643 979 644 1008 644C1033 644 1044 645 1044 668C1044 678 1034 683 1013 683L882 683C853 683 853 681 840 662L484 108L408 657C404 682 402 683 373 683L237 683C215 683 204 682 204 660C204 649 215 644 236 644C256 644 297 647 297 631C297 629 296 623 293 613L167 110C158 72 135 49 100 42C75 39 42 43 42 16C42 5 48 0 60 0C78 0 141 3 159 3C178 3 242 0 261 0C276 0 283 8 283 24C283 33 276 38 261 39C219 39 198 52 198 78C198 82 199 89 202 100L332 621L415 26C418 9 424 0 434 0C442 0 450 7 459 20L848 627L712 82C706 60 696 47 681 42C675 40 656 39 625 39C604 39 594 37 594 16Z"></path></g><g data-mml-node="TeXAtom" transform="translate(1130.7,413) scale(0.707)" data-latex="{-1}" data-mjx-texclass="ORD"><g data-mml-node="mo" data-latex="-"><path data-c="2212" d="M698 270L80 270C64 270 56 263 56 250C56 237 64 230 80 230L698 230C714 230 722 237 722 250C722 262 710 270 698 270Z"></path></g><g data-mml-node="mn" data-latex="1" transform="translate(778,0)"><path data-c="31" d="M269 666C228 624 168 603 89 603L89 564C141 564 184 572 217 588L217 82C217 64 213 52 204 47C195 42 170 39 130 39L95 39L95 0C120 2 174 3 257 3C340 3 394 2 419 0L419 39L384 39C343 39 318 42 310 47C302 52 297 64 297 82L297 636C297 660 295 666 269 666Z"></path></g></g></g><g data-mml-node="mo" data-latex="=" transform="translate(17861.8,0)"><path data-c="3D" d="M698 367L80 367C64 367 56 359 56 344C56 329 64 321 80 321L698 321C714 321 722 329 722 344C722 356 711 367 698 367M698 179L80 179C64 179 56 171 56 156C56 141 64 133 80 133L698 133C714 133 722 141 722 156C722 169 711 179 698 179Z"></path></g><g data-mml-node="mi" data-latex="C" transform="translate(18917.6,0)"><path data-c="1D436" d="M148 218C148 346 204 476 267 548C318 607 406 666 505 666C609 666 660 587 660 479C660 470 657 438 657 429C657 420 663 415 676 415C681 415 685 416 688 417C693 424 696 431 698 438L760 691C760 700 755 705 745 705C741 705 735 701 727 692L662 619C623 676 568 705 497 705C442 705 388 692 333 667C222 615 141 533 89 421C63 366 50 310 50 253C50 173 75 108 126 56C177 4 242-22 322-22C401-22 473 7 538 64C565 87 588 115 607 146C634 191 648 222 648 241C648 250 643 255 632 255C623 255 618 251 616 242C595 177 562 125 517 88C460 41 400 17 338 17C218 17 148 98 148 218Z"></path></g><g data-mml-node="msup" data-latex="C^T" transform="translate(19677.6,0)"><g data-mml-node="mi" data-latex="C"><path data-c="1D436" d="M148 218C148 346 204 476 267 548C318 607 406 666 505 666C609 666 660 587 660 479C660 470 657 438 657 429C657 420 663 415 676 415C681 415 685 416 688 417C693 424 696 431 698 438L760 691C760 700 755 705 745 705C741 705 735 701 727 692L662 619C623 676 568 705 497 705C442 705 388 692 333 667C222 615 141 533 89 421C63 366 50 310 50 253C50 173 75 108 126 56C177 4 242-22 322-22C401-22 473 7 538 64C565 87 588 115 607 146C634 191 648 222 648 241C648 250 643 255 632 255C623 255 618 251 616 242C595 177 562 125 517 88C460 41 400 17 338 17C218 17 148 98 148 218Z"></path></g><g data-mml-node="mi" transform="translate(845.3,413) scale(0.707)" data-latex="T"><path data-c="1D447" d="M344 631C344 628 343 621 340 611L208 83C204 68 200 59 197 55C188 44 154 39 94 39C63 39 49 42 49 16C49 5 56 0 69 0C120 0 192 4 235 3L317 2C331 2 386 0 403 0C420 0 428 8 428 24C428 34 416 39 391 39C339 39 309 41 300 46C297 48 295 52 295 58L430 603C433 617 436 626 439 629C443 635 467 638 511 638C566 638 604 634 623 625C642 616 652 595 652 561C652 543 649 517 644 483C642 475 641 469 641 464C641 453 646 447 657 447C666 447 672 456 675 473L702 645C703 650 704 656 704 662C704 672 694 677 673 677L125 677C99 677 97 674 89 655L30 481C27 472 25 466 24 462C24 452 29 447 40 447C48 447 55 455 60 470C85 543 110 588 133 607C159 628 209 638 282 638L321 638C332 638 344 639 344 631Z"></path></g></g><g data-mml-node="mo" data-latex="," transform="translate(21070.7,0)"><path data-c="2C" d="M139 106C107 106 86 82 86 50C86 20 109-5 139-5C153-5 165-1 174 8L175 0C175-63 154-117 112-160C105-168 101-174 101-178C101-188 105-193 114-193C123-193 135-181 152-158C186-110 203-57 203 0C203 53 185 106 139 106Z"></path></g><g data-mml-node="mspace" data-latex="\\qquad" transform="translate(21348.7,0)"></g><g data-mml-node="mi" data-latex="w" transform="translate(23515.3,0)"><path data-c="1D464" d="M590 391C590 382 595 372 606 362C629 340 641 313 641 281C641 264 635 237 623 198C586 78 539 18 482 18C435 18 412 45 412 100C412 119 416 142 423 171C441 243 460 314 477 387C479 394 480 398 480 401C480 421 469 431 447 431C427 431 414 421 407 401L367 245C352 187 341 167 341 115C341 107 341 101 342 98C319 45 290 18 255 18C205 18 180 47 180 104C180 141 197 204 231 293C242 323 248 344 248 357C248 406 212 442 163 442C118 442 84 417 59 367C39 328 29 301 29 287C29 278 34 273 45 273C58 273 60 279 64 293C88 373 120 413 160 413C174 413 181 403 181 384C181 369 175 347 164 317C127 220 108 154 108 117C108 32 165-11 252-11C294-11 328 10 355 53C375 10 416-11 479-11C541-11 590 30 625 112C648 164 691 302 691 369C691 384 690 394 689 399C685 418 666 442 644 442C618 442 590 417 590 391Z"></path></g><g data-mml-node="mo" data-latex="=" transform="translate(24509.1,0)"><path data-c="3D" d="M698 367L80 367C64 367 56 359 56 344C56 329 64 321 80 321L698 321C714 321 722 329 722 344C722 356 711 367 698 367M698 179L80 179C64 179 56 171 56 156C56 141 64 133 80 133L698 133C714 133 722 141 722 156C722 169 711 179 698 179Z"></path></g><g data-mml-node="msup" data-latex="C^T" transform="translate(25564.9,0)"><g data-mml-node="mi" data-latex="C"><path data-c="1D436" d="M148 218C148 346 204 476 267 548C318 607 406 666 505 666C609 666 660 587 660 479C660 470 657 438 657 429C657 420 663 415 676 415C681 415 685 416 688 417C693 424 696 431 698 438L760 691C760 700 755 705 745 705C741 705 735 701 727 692L662 619C623 676 568 705 497 705C442 705 388 692 333 667C222 615 141 533 89 421C63 366 50 310 50 253C50 173 75 108 126 56C177 4 242-22 322-22C401-22 473 7 538 64C565 87 588 115 607 146C634 191 648 222 648 241C648 250 643 255 632 255C623 255 618 251 616 242C595 177 562 125 517 88C460 41 400 17 338 17C218 17 148 98 148 218Z"></path></g><g data-mml-node="mi" transform="translate(845.3,413) scale(0.707)" data-latex="T"><path data-c="1D447" d="M344 631C344 628 343 621 340 611L208 83C204 68 200 59 197 55C188 44 154 39 94 39C63 39 49 42 49 16C49 5 56 0 69 0C120 0 192 4 235 3L317 2C331 2 386 0 403 0C420 0 428 8 428 24C428 34 416 39 391 39C339 39 309 41 300 46C297 48 295 52 295 58L430 603C433 617 436 626 439 629C443 635 467 638 511 638C566 638 604 634 623 625C642 616 652 595 652 561C652 543 649 517 644 483C642 475 641 469 641 464C641 453 646 447 657 447C666 447 672 456 675 473L702 645C703 650 704 656 704 662C704 672 694 677 673 677L125 677C99 677 97 674 89 655L30 481C27 472 25 466 24 462C24 452 29 447 40 447C48 447 55 455 60 470C85 543 110 588 133 607C159 628 209 638 282 638L321 638C332 638 344 639 344 631Z"></path></g></g><g data-mml-node="mi" data-latex="p" transform="translate(26958,0)"><path data-c="1D45D" d="M355 442C311 442 269 419 228 373C217 419 186 442 137 442C96 442 66 409 45 344C35 311 30 292 30 286C30 277 35 272 46 272C51 272 54 273 57 275C62 284 65 291 66 298C84 374 107 412 134 412C152 412 161 398 161 371C161 356 159 339 154 321L44-118C35-151 34-155-5-155C-23-155-32-163-32-178C-32-189-26-194-15-194C0-194 52-191 67-191C86-191 146-194 165-194C180-194 187-186 187-170C187-160 178-155 159-155C141-155 114-156 114-144C114-131 155 26 159 43C179 6 209-13 249-13C314-13 371 20 421 87C467 148 490 213 490 280C490 367 438 442 355 442M352 412C391 412 411 382 411 323C411 296 405 260 394 215C371 128 342 71 307 42C286 25 267 16 248 16C219 16 199 29 188 56C179 77 174 92 174 100L225 309C230 331 248 354 276 377C304 400 329 412 352 412Z"></path></g><g data-mml-node="mo" data-latex="." transform="translate(27461,0)"><path data-c="2E" d="M192 53C192 82 168 106 139 106C110 106 86 82 86 53C86 24 110 0 139 0C168 0 192 24 192 53Z"></path></g></g></g>`,1)]]))])]),a[2]||=e(`<p>The standard normal draw is already <code>w</code>. Its kinetic energy is <code>dot(w,w)/2</code>. A kick adds <code>ε/2 * C&#39; * gradient</code> to <code>w</code> and a drift adds <code>ε * C * w</code> to the position. Each product costs O(dk). A turn uses the dot product of an endpoint <code>w</code> with the sum of the run&#39;s momenta in those coordinates, with the endpoint correction below for BlackJAX. At a leaf an observer reads <code>w</code> as <code>z.momentum</code>, the physical velocity <code>Cw</code> as <code>z.velocity</code> and the original gradient as <code>z.gradient</code>.</p><p>Check that each entry of the active columns&#39; <code>U&#39; * U</code> is within 0.01 of the identity. Apply QR to independent active columns only. Pad unused columns with zeros and variance 1. The Julia prototypes and the dedicated C++ segment and search check the columns in the chain&#39;s arithmetic. Check replacements yourself for native calls, bound kernels, JAX and generic C++. A singular factor prevents exploration even if every step is accepted. With <code>D = I</code>, one column <code>U = [1,1]</code> and <code>S = [1/4]</code>, every drift keeps <code>q₁ + q₂</code> fixed. Extreme scales can also lose a direction through rounding.</p><p>The 0.01 check catches some mistakes. A basis that passes can still give a singular factor even in exact arithmetic. For example, take <code>D = I</code>, one column <code>u = [1, 1/16]</code> and <code>S = [1/257²]</code>. The squared length <code>257/256</code> passes, yet <code>C = I − (256/257)uuᵀ</code> sends u to zero. Use orthonormal columns even when the check passes.</p><p>Start a low-rank tree with <code>nuts_advance_state(q, L; rule, metric=:lowrank)</code>. It carries <code>standard_momentum=true</code>. Finish a saved transition from an older version there, or start a fresh tree from the last completed draw. Keep the factor fixed during a transition. A split segment continues exactly on the same backend. With no active columns, comparison with a diagonal segment is to rounding because the scaling moved.</p><p>The tests keep the doubling recursion as ordinary Julia, and the compiled loop must give its draws.</p><p><a href="/ReactiveKernelMethods.jl/dev/files/test/nuts_reference.jl" download="nuts_reference.jl">The recursion the loop must match</a> · <a href="/ReactiveKernelMethods.jl/dev/files/src/nuts.jl" download="nuts.jl">Complete method</a></p><h2 id="Test-a-join-for-a-U-turn" tabindex="-1">Test a join for a U-turn <a class="header-anchor" href="#Test-a-join-for-a-U-turn" aria-label="Permalink to “Test a join for a U-turn”">​</a></h2><p>With <code>rule=:dynamichmc</code> a run turns when its summed momentum has a negative dot product with the velocity at either end. A dot product of exactly zero is not a turn, as in DynamicHMC. With <code>rule=:stan</code> it is one, as in Stan.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">turns</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(u, v, rho) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> zero_turns</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(u, rho) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(v, rho) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    else</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(u, rho) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(v, rho) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>A join tests the run as a whole, and each of the two runs together with the nearest state of the other. Both rules make these three tests.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">join</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(a, b, height) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">rho</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    turned </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> turns</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_first, b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_last, rho)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    if</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> only_saves_work</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(height </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&gt;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        turned </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> turned </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> turns</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_first, b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_first, a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">first) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> turns</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_last, b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_last, a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">last </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">rho)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    joined </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (; a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">first, b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">last, rho, a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_first, b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_last)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> joined, turned</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>When joining two single states the three tests use the same numbers. The last two sit under <code>only_saves_work(height &gt; 0)</code> because they cannot change the result at height zero. Compiled Julia and the C, C++ and WebAssembly exports from <code>resolved_kernel</code> skip those tests at about half of all joins. Emitted JAX runs all three tests. An ordinary branch on the height made the first GPU call slower at 20 dimensions, with no slowdown observed at 100. <code>test/claims_samplers.jl</code> runs every sampler built from this text both ways and holds the outputs to the same bits.</p><p>The BlackJAX rule, <code>rule=:blackjax</code>, subtracts half of each endpoint momentum from the summed momentum. It checks the resulting vector against each endpoint velocity, and only for the run as a whole. A dot product of zero or less at either end is a turn.</p><p>The rule departs from BlackJAX in one place, a log density of <code>+Inf</code>. BlackJAX gives such a state all the weight, and a chain that draws it never moves again. Here it has no weight under any rule, and the trajectory ends there as a divergence. This is how DynamicHMC reads every log density that is not finite. For a target that never returns <code>+Inf</code> the draws are BlackJAX&#39;s.</p><p>A chain can also stand at a state whose log density is <code>+Inf</code> or NaN, where its caller started it or moved it. That state counts as one at <code>-Inf</code> does: the first state with a finite log density takes the draw. If the gradient there is not finite either, no trajectory leads away. Each transition then returns the same state and reports a divergence.</p><p>A chain leaves such a start only if the first step of some transition ends at a finite log density. A warm-up gives it few tries. Each failed transition has the acceptance rate 0, and the step-size rule answers with a much shorter step: from a step of 0.4 the next ones are 0.93, 0.09 and 0.007. A chain that is still there after about three transitions then stays. So start every chain where the log density is finite.</p><div class="backend-comparison" data-backend-comparison data-comparison-title="Stop when an endpoint turns back"><div data-backend-pane="source" data-label="Authored method"><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">turns</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(p, rho) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    inner </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (p </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">./</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    v_a </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> kinetic_velocity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">inverse_mass, p)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(v_a, inner) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">velocity, inner) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><details class="kernel-full-source"><summary>Velocity equations of the metrics</summary><a href="/ReactiveKernelMethods.jl/dev/files/src/nuts_kernels.jl" download="nuts_kernels.jl">Download nuts_kernels.jl</a><pre tabindex="0" aria-label="nuts_kernels.jl"><code>using LinearAlgebra: dot

# Policies whose arithmetic is shared by multiple NUTS tree operations.
@kernel _nuts_diagonal_velocity(metric, p) = begin
    velocity = metric .* p
end
@kernel _nuts_dense_velocity(metric, p) = begin
    velocity = metric * p
end

# C = D^½ R with R = I + U (S^½ - I) Uᵀ. Store w = Cᵀp and draw it
# directly from a standard normal. The kick takes Cᵀg and the drift Cw.
# Even with imperfect columns these are transposes of one another. No
# inverse or subtraction S - 1 enters the kinetic energy or the velocity.
@traceable _lowrank_root(U, S, x) = x .+ U * ((sqrt.(S) .- 1) .* (transpose(U) * x))
@kernel _lowrank_pull(metric, g) = begin
    pulled = _lowrank_root(metric[2], metric[3], sqrt.(metric[1]) .* g)
end
@kernel _lowrank_push(metric, w) = begin
    pushed = sqrt.(metric[1]) .* _lowrank_root(metric[2], metric[3], w)
end
# The derivative of the kinetic energy in w coordinates. Tests of a turn
# pair it with the sum of momenta in those same coordinates.
@kernel _nuts_standard_velocity(metric, p) = begin
    velocity = copy(p)
end
@kernel _lowrank_phasepoint(position, momentum, inverse_mass, control, target, kinetic_velocity,
        pull_gradient, push_velocity) = begin
    logdensity, gradient = target(position, control)
    velocity = kinetic_velocity(inverse_mass, momentum)
    pulled_gradient = pull_gradient(inverse_mass, gradient)
    pushed_velocity = push_velocity(inverse_mass, momentum)
    energy = dot(momentum, momentum) / 2 - logdensity
end
_nuts_phase(metric) = metric === :lowrank ? _lowrank_phasepoint : euclidean_phasepoint
function _factor_bindings(::Type{T}, metric) where T
    metric === :lowrank || return (;)
    K = _nuts_metric_type(T, metric)
    (; leapfrog! = _factor_leapfrog!,
       pull_gradient=_typed_kernel(_lowrank_pull, :pulled; metric=K, g=Vector{T}),
       push_velocity=_typed_kernel(_lowrank_push, :pushed; metric=K, w=Vector{T}))
end

# The low-rank metric&#39;s three entry arguments as the one value the shared tree
# reads where the other metrics read \`inverse_mass\`.
@kernel _nuts_lowrank_metric(inverse_mass, metric_directions, metric_variances) = begin
    metric = (inverse_mass, metric_directions, metric_variances)
end
# A momentum from standard normals \`z\`, distributed with covariance M.
@kernel _nuts_diagonal_momentum(metric, z) = begin
    momentum = z ./ sqrt.(metric)
end
@kernel _nuts_lowrank_momentum(metric, z) = begin
    momentum = copy(z)
end
# The same for a matrix M⁻¹ = L L&#39;: L&#39;⁻¹ z has the covariance (L L&#39;)⁻¹ = M.
# The factor is a 64-bit one, and the momentum has the type of z.
@kernel _dense_momentum(metric, z) = begin
    lower = ReactiveKernels.rk_cholesky_lower(metric)
    momentum = oftype.(z, transpose(lower) \\ z)
end

# The momentum&#39;s draw from a stream (\`_stream_momentum\`) for these two metrics:
# the same normal numbers, rounded to the chain&#39;s type and mapped as above.
@kernel _stream_dense_momentum(key, position, inverse_mass) = begin
    normals = oftype.(position, random_normals(random_fold(key, 0), 0, length(position)))
    momentum = _dense_momentum(inverse_mass, normals)
    tree_key = key
end
@kernel _stream_lowrank_momentum(key, position, inverse_mass) = begin
    normals = oftype.(position, random_normals(random_fold(key, 0), 0, length(position)))
    momentum = _nuts_lowrank_momentum(inverse_mass, normals)
    tree_key = key
end
const _STREAM_MOMENTA = (; dense=_stream_dense_momentum, lowrank=_stream_lowrank_momentum)

@kernel _nuts_logaddexp(a, b) = begin
    total = LogExpFunctions.logaddexp(a, b)
end

# The type of each metric&#39;s value, as the shared tree reads it.
_nuts_metric_type(::Type{T}, metric::Symbol) where {T} = _nuts_metric_type(T, Val(metric))
_nuts_metric_type(::Type{T}, ::Val{:diagonal}) where {T} = Vector{T}
_nuts_metric_type(::Type{T}, ::Val{:dense}) where {T} = Matrix{T}
_nuts_metric_type(::Type{T}, ::Val{:lowrank}) where {T} = Tuple{Vector{T},Matrix{T},Vector{T}}
_nuts_metric_type(::Type{T}, ::Val{M}) where {T,M} = throw(ArgumentError(&quot;unknown metric $M&quot;))

# Whether a run of the tree that waits keeps the velocities at its ends
# (\`nuts\`), on every target. One method for each metric that keeps them.
# Under any other metric a waiting run keeps its momenta only.
#
# The dense metric keeps them to save a matrix product. For low rank the
# turning velocity is w itself. The optional kept form of a segment is
# retained for callers that ask for that layout.
_nuts_keeps_velocities(metric::Symbol) = _nuts_keeps_velocities(Val(metric))
_nuts_keeps_velocities(::Val) = false
_nuts_keeps_velocities(::Val{:dense}) = true

function _nuts_kernels(::Type{T}, metric, rule) where {T}
    V = Vector{T}
    K = _nuts_metric_type(T, metric)
    rk = _typed_kernel
    velocity = metric === :diagonal ? _nuts_diagonal_velocity :
        metric === :lowrank ? _nuts_standard_velocity : _nuts_dense_velocity
    momentum = metric === :diagonal ? rk(_nuts_diagonal_momentum, :momentum; metric=K, z=V) :
        metric === :lowrank ? rk(_nuts_lowrank_momentum, :momentum; metric=K, z=V) : nothing
    (; velocity=rk(velocity, :velocity; metric=K, p=V),
       # BlackJAX moves the position along the gradient of dot(M⁻¹ p, p) / 2,
       # which it differentiates in both occurrences of p: two products with
       # a dense M⁻¹, each halved. M⁻¹ is symmetric, so that is M⁻¹ p, the
       # velocity, and one product.
       drift_velocity=rk(velocity, :velocity; metric=K, p=V),
       logaddexp=rk(_nuts_logaddexp, :total; a=T, b=T), momentum)
end
</code></pre></details><details class="kernel-full-source"><summary>Complete trajectory and doubling method</summary><a href="/ReactiveKernelMethods.jl/dev/files/src/nuts.jl" download="nuts.jl">Download nuts.jl</a><pre tabindex="0" aria-label="nuts.jl"><code># The No-U-Turn sampler of Hoffman &amp; Gelman with Betancourt&#39;s multinomial
# proposal, written without recursion, as NumPyro and BlackJAX run it: one
# leapfrog step at a time.
#
# A trajectory doubles until it turns back on itself. Doubling number k adds a
# new half of 2^k states at one end. The half is a binary tree over its states
# in the order of integration: a subtree of 2^j states is two neighbouring
# subtrees of 2^(j-1), joined. \`extend!\` adds one state and joins every pair of
# subtrees that the state completes, so one subtree waits per height:
# \`pending[j + 1]\` is the one of 2^j states.
#
# \`nuts\` stops as DynamicHMC does and \`blackjax_nuts\` as BlackJAX does, and each
# gives that implementation&#39;s draws from the same random numbers. These kernels
# change the representation and the execution of both; see THIRD_PARTY_NOTICES.md.
# With \`zero_turns\`, \`nuts\` stops as Stan does: its three tests of a join also
# count a dot product of exactly zero.

# What the two rules below have in common: the loop over doublings, the choice
# of the draw and the tape. A rule adds what it keeps of a trajectory and when
# that turns: \`seed_tree!\`, \`extend!\`, \`finish_doubling!\` and \`end_transition!\`.
# A builder gives all four at entry. A state that holds the tree may leave the threshold out (\`nuts_tree\`).
@kernel nuts_trajectory(z, step_size, max_depth, divergence_threshold = oftype(step_size, 1000)) = begin
    expanding = (num_doublings &lt; max_depth) &amp; !diverged &amp; !turning

    step!() = begin
        begin_transition!()
        while expanding
            begin_doubling!()
            for leaf in 0:(half_size - 1)
                extend!(leaf)
                (diverged | turning) &amp;&amp; break
            end
            finish_doubling!()
        end
        end_transition!()
    end

    # The body of that loop, one leapfrog step per call, for lanes that each
    # follow their own tree: after \`begin_transition!()\` and \`begin_doubling!()\`,
    # each call adds one state, and \`in_transition\` turns false when the
    # trajectory ends.
    nuts_advance!() = begin
        extend!(leaf)
        leaf += 1
        if (leaf == half_size) | diverged | turning
            finish_doubling!()
            if expanding
                begin_doubling!()
            else
                end_transition!()
                in_transition = false
            end
        end
    end

    begin_transition!() = begin
        refresh!()
        seed_tree!()
    end

    # A trajectory of one state: both ends, the draw and the new half&#39;s draw are z.
    #
    # A caller can start a chain, or move it, to where the log density is NaN or Inf. Measured from the energy
    # there, no other state would ever have weight, and the chain would stay for good. It counts as a state of
    # density zero, as one at -Inf does: the first state with a density takes the draw.
    seed_ends!() = begin
        momentum0 = z.momentum
        without_density = isnan(z.energy) | (z.logdensity == oftype(z.logdensity, Inf))
        energy0 = ifelse(without_density, oftype(z.energy, Inf), z.energy)
        left = (; z.position, z.momentum, z.logdensity, z.gradient)
        right = copy(left)
        proposal = (; z.position, z.momentum, z.logdensity, z.gradient, z.energy)
        candidate = copy(proposal)
    end

    # The weight of that one state, the acceptance of no proposal yet, and a tape
    # without the shares of the transition before: \`n_states\` is still that
    # transition&#39;s count here, and the rule sets it to zero next.
    seed_weights!() = begin
        weight = zero(step_size)
        sum_log_accept = oftype(step_size, -Inf)
        # The two sums of a half. The first state of every half sets both (\`propose_first!\`), so nothing reads
        # these two values. They are assigned here so that a transition does not take the two at entry:
        # the schedule cannot show that the loop over a half&#39;s states writes them before they are read.
        half_weight = zero(step_size)
        half_accept = zero(step_size)
        if record
            zero_weight = zero(step_size)
            for old_row in 1:n_states
                leaf_weights[old_row + 1] = zero_weight
            end
        end
    end

    # That state&#39;s row of the tape, and its observation. \`n_states\` is zero.
    record_seed!() = begin
        if record
            leaf_weights[n_states + 1] = one(step_size)
            energy_error = weight
            record_state!()
        end
        if observe
            observe_initial!(; z=point)
        end
    end

    # The new half starts at one end of the trajectory and doubles its length.
    begin_doubling!() = begin
        half_size = 2^num_doublings
        forward, subtree_key, choice_key = doubling(tree_key, num_doublings)
        signed_step = ifelse(forward, step_size, -step_size)
        if forward
            copy!(z, right)
        else
            copy!(z, left)
        end
        leaf = 0
    end

    # What the state z counts for: its energy error, its share of the
    # acceptance rate, whether it diverged, and its row of the tape.
    #
    # A state that the target cannot evaluate has no weight. DynamicHMC reads
    # every log density that is not finite as -Inf, also one of +Inf. BlackJAX
    # reads only NaN so, and gives a state at +Inf all the weight: a chain that
    # takes it never moves again. Here both rules do as DynamicHMC does.
    weigh_state!() = begin
        energy_error = energy0 - z.energy
        unusable = isnan(energy_error) | (z.logdensity == oftype(z.logdensity, Inf))
        energy_error = ifelse(unusable, oftype(energy_error, -Inf), energy_error)
        log_accept = min(energy_error, zero(energy_error))
        diverged = energy_error &lt; -divergence_threshold
        if record
            leaf_weights[n_states + 1] = zero_weight
            record_state!()
        end
        if observe
            observe_leaf!(; z=point, energy_error, index=n_states)
        end
    end

    # The half proposes each of its states with probability proportional to
    # exp(-energy). It holds one of them, at first its first state.
    propose_first!() = begin
        copy!(candidate, z)
        half_weight = energy_error
        half_accept = log_accept
    end

    # A later state z takes the place of the one that the half holds, with z&#39;s
    # share of the weight so far. The choice is made at every state, not once
    # per joined pair: that keeps the draws that earlier versions gave for a
    # key. \`leaf\` counts the states of the half from zero.
    propose_next!(leaf) = begin
        probability = inv(one(half_weight) + exp(half_weight - energy_error))
        take = choose_leaf(subtree_key, leaf, probability)
        if take
            copy!(candidate, z)
        end
        half_weight = logaddexp(half_weight, energy_error)
        half_accept = logaddexp(half_accept, log_accept)
    end

    # The new half takes the draw with probability min(1, w_new / w_old).
    accept_half!() = begin
        log_switch = min(half_weight - weight, zero(weight))
        probability = exp(log_switch)
        take = choose_doubling(choice_key, probability)
        if take
            copy!(proposal, candidate)
        end
        if record
            reweight_tape!()
        end
        weight = logaddexp(weight, half_weight)
    end

    # With \`record\`, a tape holds every state in the order of integration, its
    # energy error and its probability of being the draw.
    record_state!() = begin
        leaf_positions[n_states + 1] = z.position
        leaf_gradients[n_states + 1] = z.gradient
        energy_errors[n_states + 1] = energy_error
    end
    # The new half takes the draw with \`probability\`. The states before it keep
    # their shares of the rest, and its own states share \`probability\` in
    # proportion to exp(-energy).
    #
    # From a start without a density the first state with one has the weight
    # Inf. It is the draw and stays it: against a later half, which has the
    # weight Inf too, \`log_switch\` is NaN, and no draw is below that.
    reweight_tape!() = begin
        stay_probability = ifelse(isnan(log_switch), one(log_switch), -expm1(log_switch))
        for old_row in 1:half_size
            leaf_weights[old_row] = leaf_weights[old_row] * stay_probability
            new_row = old_row + half_size
            share = ifelse(energy_errors[new_row] == half_weight, one(half_weight), exp(energy_errors[new_row] - half_weight))
            leaf_weights[new_row] = ifelse(probability &gt; 0, probability * share, zero(probability))
        end
    end
end

# \`nuts\` reads of the phase point z only its position, momentum, velocity,
# gradient, energy, log density and the constant metric \`z.inverse_mass\`, with
# which the momentum at an end of a run gives the velocity there. The draw of a new
# momentum also depends on the metric: it is \`refresh!\`, which stands beside
# the phase point (\`euclidean_refresh\`).
@kernel nuts(z, step_size, max_depth, divergence_threshold) = begin
    # A run of consecutive states: the momenta at its two ends and their sum
    # over the run. A join also needs the velocities at the two ends, and the
    # run that grows carries them.
    #
    # A run that waits has one of two forms, fixed when the method is built
    # (\`keep_velocities\`). Under a dense metric, where a velocity is a product
    # with a full matrix, the run keeps its velocities: then no join computes
    # one, and a chain carries two more vectors for every height of the tree.
    # Under a diagonal or a low-rank metric the run keeps its momenta only,
    # and \`moving\` computes the two velocities for a join; a low-rank segment
    # can be built in the first form. These four functions are all that knows
    # the form.
    #
    # The run of the one state z, as it waits.
    span() = keep_velocities ?
        (; first=z.momentum, last=z.momentum, rho=z.momentum, v_first=z.velocity, v_last=z.velocity) :
        (; first=z.momentum, last=z.momentum, rho=z.momentum)
    # A run with its velocities as it waits, and a waiting run with its velocities.
    kept(a) = keep_velocities ? a : (; a.first, a.last, a.rho)
    moving(a) = keep_velocities ? a :
        (; a.first, a.last, a.rho, v_first=velocity_of(a.first), v_last=velocity_of(a.last))
    # A run as it waits, seen from its other end.
    reversed(a) = keep_velocities ?
        (; first=a.last, last=a.first, a.rho, v_first=a.v_last, v_last=a.v_first) :
        (; first=a.last, last=a.first, a.rho)
    velocity_of(p) = kinetic_velocity(z.inverse_mass, p)

    # Does a run whose momenta sum to rho move against the velocity u or v at
    # either end? As DynamicHMC stops, a dot product of exactly zero is no
    # turn. As Stan stops (\`rule=:stan\`), it is one.
    turns(u, v, rho) = begin
        if zero_turns
            return (dot(u, rho) &lt;= 0) | (dot(v, rho) &lt;= 0)
        else
            return (dot(u, rho) &lt; 0) | (dot(v, rho) &lt; 0)
        end
    end

    # Two neighbouring runs of 2^height states each as one, and whether it
    # turns: as a whole, or either run together with the nearest state of the
    # other. For two single states those three tests are one and the same, on
    # the same numbers, so the two further ones only repeat the first.
    join(a, b, height) = begin
        rho = a.rho .+ b.rho
        turned = turns(a.v_first, b.v_last, rho)
        if only_saves_work(height &gt; 0)
            turned = turned | turns(a.v_first, b.v_first, a.rho .+ b.first) | turns(a.v_last, b.v_last, a.last .+ b.rho)
        end
        joined = (; a.first, b.last, rho, a.v_first, b.v_last)
        return joined, turned
    end

    # The next state of the new half, joined with the subtrees it completes.
    # \`leaf\` counts the states of the half from zero.
    extend!(leaf) = begin
        leapfrog!(z; step_size=signed_step)
        n_states += 1
        weigh_state!()
        if leaf == 0
            propose_first!()
        else
            propose_next!(leaf)
        end
        if !diverged
            join_pending!(leaf)
        end
    end

    # The new state as a subtree of its own, joined with every waiting subtree
    # that it completes: one join for each trailing one bit of \`leaf\`. All joins
    # of a state are here, so that a program for many chains can do them in one
    # pass over the waiting subtrees without a change elsewhere. The sum of the
    # momenta goes from height to height, in this order of addition.
    join_pending!(leaf) = begin
        tree = (; first=z.momentum, last=z.momentum, rho=z.momentum, v_first=z.velocity, v_last=z.velocity)
        height = 0
        while isodd(leaf &gt;&gt; height) &amp; !turning
            waiting = pending[height + 1]
            tree, turning = join(moving(waiting), tree, height)
            height += 1
        end
        pending[height + 1] = kept(tree)
    end

    # A trajectory of the one state z.
    seed_tree!() = begin
        seed_ends!()
        path = span()
        pending = Vector{typeof(path)}(undef, max_depth)    # the subtree that waits at each height
        seed_weights!()
        n_states = 0
        num_doublings = 0
        num_joined = 0
        diverged = false
        turning = false
        record_seed!()
    end

    finish_doubling!() = begin
        sum_log_accept = logaddexp(sum_log_accept, half_accept)
        if !diverged &amp; !turning
            accept_half!()
            num_joined += 1
            half = pending[num_doublings + 1]
            if forward
                joined, turning = join(moving(path), moving(half), num_doublings)
                path = kept(joined)
                copy!(right, z)
            else
                # Seen from its left end, the trajectory runs the other way.
                joined, turning = join(moving(reversed(path)), moving(half), num_doublings)
                path = reversed(joined)
                copy!(left, z)
            end
        end
        num_doublings += 1
    end

    end_transition!() = begin
        copy!(z, proposal)
        depth = num_joined
        # A mean of probabilities. Summed as logarithms it can round to more
        # than 1, and DynamicHMC limits it here.
        acceptance_rate = min(exp(sum_log_accept) / n_states, one(step_size))
    end
end

# The same sampler with the stopping rule and the arithmetic of BlackJAX, but for
# a log density of +Inf, which has no weight here (\`weigh_state!\`). It
# differs from \`nuts\` in four ways. A waiting subtree is kept as its first
# momentum and the sum of the half up to that state, so the momenta of a joined
# run are summed as a difference of two running sums. A run turns when it moves
# against the velocity at an end or across it (\`&lt;=\`), tested on the sum without
# half of each end momentum, and only for the run as a whole. A state that
# diverged still joins, and a half that stopped early still extends the
# trajectory. The position moves along the gradient of the kinetic energy
# (\`drift\`), which is the velocity.
#
# This text keeps BlackJAX&#39;s arithmetic for the same-key comparison, so it is
# written for a Euclidean phase point: it reads the metric \`z.inverse_mass\`.
# With a diagonal metric the values are BlackJAX&#39;s bit for bit. With a dense
# metric they agree to rounding, and bit for bit where the products are summed
# in the same order: BlackJAX sums two halved products for the drift where
# this text has one.
@kernel blackjax_nuts(z, step_size, max_depth, divergence_threshold) = begin
    # Does the run from the state with momentum p to z, whose momenta sum to rho, turn?
    turns(p, rho) = begin
        inner = rho .- (p .+ z.momentum) ./ 2
        v_a = kinetic_velocity(z.inverse_mass, p)
        return (dot(v_a, inner) &lt;= 0) | (dot(z.velocity, inner) &lt;= 0)
    end

    extend!(leaf) = begin
        if factor_step
            leapfrog!(z; step_size=signed_step)
        else
            z.momentum = z.momentum .+ (signed_step / 2) .* z.gradient
            drift_velocity = drift(z.inverse_mass, z.momentum)
            z.position = z.position .+ signed_step .* drift_velocity
            z.momentum = z.momentum .+ (signed_step / 2) .* z.gradient
        end
        n_states += 1
        weigh_state!()
        if leaf == 0
            propose_first!()
            half_sum = z.momentum
        else
            propose_next!(leaf)
            half_sum = half_sum .+ z.momentum
        end
        join_pending!(leaf)
    end

    # All joins of the new state: one for each trailing one bit of \`leaf\`. A
    # waiting subtree is the first momentum of its run and the sum of the half
    # up to that state, so the momenta of a joined run sum to a difference.
    join_pending!(leaf) = begin
        tree = (; first=z.momentum, sum=half_sum)
        height = 0
        while isodd(leaf &gt;&gt; height) &amp; !turning
            waiting = pending[height + 1]
            rho = (half_sum .- waiting.sum) .+ waiting.first
            turning = turns(waiting.first, rho)
            tree = waiting                          # the joined run starts where the waiting one did
            height += 1
        end
        pending[height + 1] = tree
    end

    seed_tree!() = begin
        seed_ends!()
        total = momentum0                       # the sum of the trajectory&#39;s momenta
        half_sum = momentum0
        tree = (; first=z.momentum, sum=half_sum)
        pending = Vector{typeof(tree)}(undef, max_depth)
        seed_weights!()
        n_states = 0
        num_doublings = 0
        diverged = false
        turning = false
        record_seed!()
    end

    finish_doubling!() = begin
        sum_log_accept = logaddexp(sum_log_accept, half_accept)
        if !diverged &amp; !turning
            accept_half!()
        end
        total = total .+ half_sum
        if forward
            far_turn = turns(left.momentum, total)
            copy!(right, z)
        else
            far_turn = turns(right.momentum, total)
            copy!(left, z)
        end
        turning = turning | far_turn
        num_doublings += 1
    end

    end_transition!() = begin
        copy!(z, proposal)
        depth = num_doublings
        # BlackJAX returns this quotient as it is, also where it rounds to more
        # than 1.
        acceptance_rate = exp(sum_log_accept) / n_states
    end
end

# A new momentum for a Euclidean phase point, drawn for its metric from the
# transition&#39;s key, and the key that the rest of the transition draws from.
@kernel euclidean_refresh(z, key) = begin
    refresh!() = begin
        momentum0, tree_key = momentum_and_tree(key, z.position, z.inverse_mass)
        z.momentum = momentum0
    end
end

# One transition of a chain whose draws come from a stream. The state carries
# the number of the transition, counted from 1, and moves it on, so that who
# runs the chain folds no key and counts nothing.
@kernel _nuts_chain_step(chain_key, transition) = begin
    chain_step!() = begin
        transition = counted_from_one(transition)
        key = transition_key(chain_key, transition)
        step!()
        transition += 1
        transition = counted_from_one(transition)
    end
end

const _NUTS_RULES = (:dynamichmc, :stan, :blackjax)
# A rule type is given as a value of it, \`StanRule()\`. The type alone is a slip that the words name.
_nuts_rule(rule) = rule in _NUTS_RULES ? rule : throw(ArgumentError(&quot;unknown stopping rule $rule&quot; *
    (rule isa Type &amp;&amp; rule &lt;: NUTSRule ? &quot;: a rule type is given as a value of it, \`$rule()\`&quot; : &quot;&quot;)))
_nuts_states(rule) = (nuts_trajectory, rule === :blackjax ? blackjax_nuts : nuts, euclidean_refresh)
# What the text of a rule takes as fixed when a method is built from it.
# \`keep_velocities\` is the form of a run that waits (\`nuts\`): what the metric
# keeps on every target (\`_nuts_keeps_velocities\`), unless a builder whose
# tree no caller holds was asked for the other form (\`nuts_segment_method\`).
# \`zero_turns\` is Stan&#39;s test of a turn. The pieces of a method say which rule they are of, and a builder
# takes the test from them (\`_zero_turns\`).
_nuts_constants(rule, metric; record, observe, keep_velocities=_nuts_keeps_velocities(metric),
        zero_turns=rule === :stan) =
    rule === :blackjax ? (; record, observe, zero_turns, keep_velocities, factor_step=metric === :lowrank) :
        (; record, observe, zero_turns, keep_velocities)
# Where added code may listen: at the first state of a transition, and at every
# state a leapfrog step adds, after it is weighed. Both pass the phase point as
# \`z\`; a leaf also its \`energy_error\` and its \`index\`, the number of the state.
# A listener takes those it names. \`z\` is the group \`point\` of the builder
# (\`_POINT\`): the position, the momentum and what the phase point computes from
# them, \`logdensity\`, \`gradient\`, \`velocity\` and \`energy\`. The phase point&#39;s
# other inputs are the method&#39;s, the metric and the control; a point does not
# pass them, and a chain that keeps its metric does not offer it.
# \`energy_error\` is the energy of the transition&#39;s first state less the energy
# of this one, and \`-Inf\` where that difference is NaN or the log density is
# \`+Inf\`. A first state whose log density is NaN or \`+Inf\` counts with the
# energy \`+Inf\`. The
# transition&#39;s \`acceptance_rate\` is the mean of \`exp(min(energy_error, 0))\` over
# these states: NUTS accepts no single state.
const _NUTS_POINTS = (:observe_initial!, :observe_leaf!)
# Where a chain that runs this transition lets added code listen besides: once in a chain, in its first round and
# before its first transition. There a listener starts what it keeps over the whole run. The point passes the
# \`position\` that the chain starts from, which gives a field its shape, and no phase point: no momentum is drawn yet,
# so a momentum and an energy would belong to no trajectory. The first \`observe_initial!\` follows from the same
# position and passes its log density and its gradient.
# Each chain calls it behind a condition on its own state, which a chain that goes on from stored values has passed.
# So it is not called there again, and not at a restart of the warm-up either. The loop of a method that takes
# examples is its caller&#39;s, and so is the start of a run: such a method has no such point.
const _NUTS_CHAIN_POINTS = (:observe_chain_start!,)
# What a layer may replace: the test of a turn. \`nuts\` has \`turns(u, v, rho)\`
# and \`blackjax_nuts\` has \`turns(p, rho)\`, so a layer names the state it is for.
# The second assigns \`inner\` and \`v_a\`. No other statement names either, and none
# may before a call of \`turns\`, or of a method that calls it: a layer may leave
# the assignments out (the head of kernel_extensions.jl, &quot;Which routine the
# author may open&quot;).
const _NUTS_OPEN = _OPEN_ROUTINES
# What the header of an extension may name besides the inputs: the number of
# doublings done, 0 while the first tree is built. A tree of \`num_doublings\`
# doublings has \`2^num_doublings\` states.
const _NUTS_OFFERED = (:num_doublings,)
# What a chain that runs this transition offers besides. On the single
# transition these two are inputs, which a header names anyway; a chain keeps
# them in its state, and offers them so that an observer written for the
# transition runs on the chain. At both points the value is the one that the
# transition under way uses: the warm-up assigns \`step_size\` in its first search,
# before any transition, and after a transition&#39;s last leaf; the fixed-metric
# chain after a transition&#39;s last leaf, and between rounds when it freezes the
# metric, where it ends every transition that is under way. Neither assigns
# \`max_depth\`. \`inverse_mass\` is not offered: its form differs by metric.
const _NUTS_CHAIN_OFFERED = (:step_size, :max_depth)

# Which texts make up a NUTS method (kernel_extensions.jl). Beside the Symbols,
# a rule can be a value of a type that describes it, and an ordinary Julia
# function gives the texts of its method for a metric. Another package adds a
# rule with its own type and one method, \`nuts_pieces(::ItsRule, metric::Val)\`,
# and can choose by the metric too, as in \`nuts_pieces(::ItsRule, ::Val{:dense})\`.
# Every builder of a NUTS method takes its texts from here.
&quot;&quot;&quot;
    NUTSRule

The supertype of a value that describes the stopping rule of a NUTS method. A builder of a NUTS method
takes such a value as \`rule\`, beside the Symbols: \`DynamicHMCRule()\`, \`StanRule()\` and \`BlackJAXRule()\`
give the methods of \`:dynamichmc\`, \`:stan\` and \`:blackjax\`.

Another package describes a method of its own with a subtype and one method of [\`nuts_pieces\`](@ref),
which returns the texts the method is built from:

    struct CountedRule &lt;: NUTSRule end
    ReactiveKernelMethods.nuts_pieces(::CountedRule, metric::Val) =
        merge(nuts_pieces(DynamicHMCRule(), metric), leaf_count)

\`reactive_nuts_method(; value_and_gradient, rule=CountedRule())\` is then the method that
\`observers=(leaf_count,)\` gives. The texts of a subtype are DynamicHMC&#39;s, with what it merges into them:
a subtype of another package takes DynamicHMC&#39;s kernels, so its pieces are built on \`DynamicHMCRule()\` or
on \`StanRule()\`, and pieces built on \`BlackJAXRule()\` are refused under it.
&quot;&quot;&quot;
abstract type NUTSRule end
&quot;&quot;&quot;\`DynamicHMCRule()\`: the stopping rule of \`rule=:dynamichmc\`, as a [\`NUTSRule\`](@ref).&quot;&quot;&quot;
struct DynamicHMCRule &lt;: NUTSRule end
&quot;&quot;&quot;\`StanRule()\`: the stopping rule of \`rule=:stan\`, as a [\`NUTSRule\`](@ref).&quot;&quot;&quot;
struct StanRule &lt;: NUTSRule end
&quot;&quot;&quot;
\`BlackJAXRule()\`: the stopping rule of \`rule=:blackjax\`, as a [\`NUTSRule\`](@ref). The draws are BlackJAX&#39;s, but for a
target that returns a log density of \`+Inf\` ([\`reactive_nuts_method\`](@ref)).
&quot;&quot;&quot;
struct BlackJAXRule &lt;: NUTSRule end

&quot;&quot;&quot;
    nuts_pieces(rule, metric)

The texts that a NUTS method is built from, for a stopping rule and a metric. \`rule\` is a Symbol or a
[\`NUTSRule\`](@ref); \`metric\` is the builder&#39;s Symbol, or a \`Val\` of it where a method chooses by the metric,
as in \`nuts_pieces(::MyRule, ::Val{:dense})\`.

\`merge(pieces, observer)\` returns the pieces with one more observer behind those they have, and leaves
\`pieces\` as it was.

The pieces say which rule they are of, and a method takes its test of a turn from them. So
\`nuts_pieces(:stan, metric)\` and \`nuts_pieces(StanRule(), metric)\` give Stan&#39;s method wherever they are
built from: under a builder that is given them, under the warm-up, which has no \`rule\`, and under a rule
type of another package whose method builds on them.

A builder takes pieces as \`pieces=\`, in place of those of its \`rule\`. With pieces of DynamicHMC&#39;s rule or
of Stan&#39;s, \`rule\` is left out. Pieces of BlackJAX&#39;s rule are given together with \`rule=:blackjax\`: the
kernels of a method are those of the builder&#39;s \`rule\`, and DynamicHMC&#39;s, which it has where \`rule\` is left
out, serve Stan&#39;s texts too. A \`rule\` of the package beside pieces that are of another rule is refused.
&quot;&quot;&quot;
nuts_pieces(rule, metric::Symbol) = nuts_pieces(rule, Val(metric))
nuts_pieces(rule::Symbol, ::Val) = _KernelPieces(_nuts_states(_nuts_rule(rule));
    points=_NUTS_POINTS, open=_NUTS_OPEN, offered=_NUTS_OFFERED, rule)
nuts_pieces(::DynamicHMCRule, metric::Val) = nuts_pieces(:dynamichmc, metric)
nuts_pieces(::BlackJAXRule, metric::Val) = nuts_pieces(:blackjax, metric)
# Stan stops as DynamicHMC does and also at a dot product of exactly zero: the
# texts of \`:stan\` with the test of a turn replaced. (\`rule=:stan\` reaches the
# same test through the constant \`zero_turns\`, which these pieces say too and
# which the replaced test does not read.)
nuts_pieces(::StanRule, metric::Val) = merge(nuts_pieces(:stan, metric), stan_turns; replace=(:turns,))
@kernel stan_turns() = begin
    nuts.turns(u, v, rho) = (dot(u, rho) &lt;= 0) | (dot(v, rho) &lt;= 0)
end

# The built-in rule on whose arithmetic the texts of a rule are written: it
# gives the kernels they call and what they take as fixed.
nuts_family(rule) = _nuts_rule(rule)
nuts_family(::NUTSRule) = :dynamichmc
nuts_family(::BlackJAXRule) = :blackjax
# Is the rule a type of another package? Such a rule is of DynamicHMC&#39;s family,
# whatever its method of \`nuts_pieces\` builds on. The refusal below tells its
# author the two rules to build on, and does not name \`nuts_family\`, which is
# not public.
_rule_of_another_package(rule) = rule isa NUTSRule &amp;&amp; !(rule isa Union{DynamicHMCRule,StanRule,BlackJAXRule})
# The rule of the package that a \`rule\` names: a Symbol names itself, the package&#39;s three types name
# theirs, and a rule type of another package names none.
_nuts_rule_name(rule) = _nuts_rule(rule)
_nuts_rule_name(::DynamicHMCRule) = :dynamichmc
_nuts_rule_name(::StanRule) = :stan
_nuts_rule_name(::BlackJAXRule) = :blackjax
_nuts_rule_name(::NUTSRule) = nothing
# The rule that a builder with the keywords \`rule\` and \`pieces\` builds by. \`rule\` is \`nothing\` where the
# caller left it out, which is DynamicHMC&#39;s rule. Pieces say which rule they are of, and the method takes
# its test of a turn from them (\`_zero_turns\`). So a rule of the package beside pieces of another rule
# says two things, and is refused. A rule type of another package names no rule of the package: its
# method takes what its pieces say. Pieces of the other family of kernels are refused with the text they
# hold (\`_nuts_method_pieces\`).
function _nuts_asked(@nospecialize(rule), @nospecialize(pieces))
    isnothing(rule) &amp;&amp; return :dynamichmc
    named = _nuts_rule_name(rule)
    said = pieces isa _KernelPieces ? pieces.rule : nothing
    (isnothing(named) || isnothing(said) || named === said || (named === :blackjax) != (said === :blackjax)) &amp;&amp;
        return rule
    throw(ArgumentError(&quot;the pieces are of the rule \`$(repr(said))\`, and the builder was given &quot; *
        &quot;\`rule=$(repr(rule))\`. Pieces say which rule they are of, and a method takes its test of a turn from &quot; *
        &quot;them: leave \`rule\` out, or build the pieces with \`nuts_pieces\` on the rule that is meant&quot;))
end
# Does the method count a dot product of exactly zero as a turn? The text of \`nuts\` holds that fixed
# (\`zero_turns\`), and the pieces say it with the rule they are of, which is Stan&#39;s or not. Pieces that say
# no rule leave it to the builder&#39;s.
_zero_turns(pieces::_KernelPieces, rule) = something(pieces.rule, rule) === :stan

# The first of \`states\` that stands in \`other\` and not in \`mine\`, or \`nothing\`.
# A state is a large immutable value of a type of its own. Where Julia knows the
# types of both sides, it compiles \`===\` field by field: a \`filter\` with a
# closure took a sixth of a first build&#39;s code generation for that. Here the
# types are not known, \`===\` is one call, and the loop is compiled once for all
# states (\`test/builder_new_target.jl\`).
Base.@nospecializeinfer function _state_of_another(@nospecialize(states::Tuple), @nospecialize(mine::Tuple),
        @nospecialize(other::Tuple))
    for i in 1:nfields(states)
        state = getfield(states, i)
        _stands_in(state, other) &amp;&amp; !_stands_in(state, mine) &amp;&amp; return state
    end
    nothing
end
Base.@nospecializeinfer function _stands_in(@nospecialize(state), @nospecialize(states::Tuple))
    for i in 1:nfields(states)
        getfield(states, i) === state &amp;&amp; return true
    end
    false
end

# The texts that a builder makes its method from: those of the rule and the
# metric, or the \`pieces\` it was given; the builder&#39;s own states behind them;
# and then the extensions given by keyword. \`layers\` are states that replace a
# routine of \`_NUTS_OPEN\`, and \`observers\` are states that listen at \`_NUTS_POINTS\`
# and at the points that the builder&#39;s own states name (\`points\`).
function _nuts_method_pieces(rule, metric, more::Tuple=(); pieces=nothing, layers=(), observers=(), offered=(),
        points=(), added=(), ruled::Bool=true)
    # Where the extensions came from that the pieces bring: for the refusal of one that is given again.
    held = isnothing(pieces) ? &quot;the pieces of \`rule=$(repr(rule))\` hold it&quot; : &quot;the pieces given as \`pieces=\` hold it&quot;
    pieces = isnothing(pieces) ? nuts_pieces(rule, metric) : pieces
    # The kernels follow the rule&#39;s family, and the texts follow the pieces:
    # the two have to be of one family. \`ruled\` says that the builder has a
    # keyword \`rule\`, which a chain has not.
    family = nuts_family(rule)
    mine, other = _nuts_states(family), _nuts_states(family === :blackjax ? :dynamichmc : :blackjax)
    foreign = _state_of_another(pieces.states, mine, other)
    isnothing(foreign) || throw(ArgumentError(
        &quot;the pieces hold the text \`$(foreign.name)\`, which is the text of another rule than this method&#39;s, &quot; *
        &quot;\`$(repr(rule))\`. A method takes its kernels from its rule and its texts from the &quot; *
        &quot;pieces, so the two are of one rule&quot; * (_rule_of_another_package(rule) ?
            &quot;. A rule type of another package takes DynamicHMC&#39;s kernels in this version: build its pieces with &quot; *
            &quot;\`nuts_pieces\` on \`DynamicHMCRule()\` or \`StanRule()\`&quot; :
            &quot;: build the pieces with \`nuts_pieces\` on that rule&quot; * (ruled &amp;&amp; !isnothing(pieces.rule) ?
                &quot;, or give the builder \`rule=$(repr(pieces.rule))\`, which is the rule of these pieces&quot; : &quot;&quot;))))
    # The builder&#39;s own states come with their points and with what their author offers for reading.
    isempty(more) || (pieces = _pieces(pieces; states=(pieces.states..., more...), points=(pieces.points..., points...),
        offered=(pieces.offered..., (n for n in offered if n ∉ pieces.offered)...)))
    # The inputs that the builder&#39;s caller added for the extensions (\`_check_added\`).
    _with_extensions(_pieces(pieces; added); layers, observers, held)
end

&quot;&quot;&quot;
    reactive_nuts_method(; logdensity, ad_backend, ...)
    reactive_nuts_method(; value_and_gradient, rule=nothing, metric=:diagonal,
                         float_type=Float64, randomness=nuts_randomness(), record_leaves=false,
                         pieces=nothing, observers=(), inputs=(;), axes=(;))

Construct one fixed-metric NUTS transition. With a cached initial log
density and gradient, the transition evaluates the target once per leaf.

Give one target. A \`value_and_gradient\` binding takes \`(position, control)\`
and returns \`(logdensity, gradient)\`. Or give a \`logdensity\` kernel with one
scalar result and the \`ad_backend\` that differentiates it in the position,
such as \`AutoEnzyme()\` after \`using DifferentiationInterface, Enzyme\`.
The kernel takes the position alone or the position and the state&#39;s
\`control\`, in that order. Pass the model&#39;s data as \`control\` to
[\`reactive_nuts_state\`](@ref) or [\`reactive_nuts_prototypes\`](@ref).
For [\`jax_nuts_source\`](@ref) declare the data type in the kernel.
The \`logdensity\` of a state or prototype is the cached number at its
position. It accompanies the cached gradient.

\`rule\` is \`:dynamichmc\`, which it is where it is left out, \`:stan\` or
\`:blackjax\`, and \`metric\` is \`:diagonal\` or \`:dense\`. \`:stan\` makes the three
turn tests of \`:dynamichmc\` and also counts a dot product of exactly zero as a
turn, as Stan does. \`:blackjax\` gives BlackJAX&#39;s draws, but for a target that
returns a log density of \`+Inf\`. BlackJAX draws such a state and then never
moves again.

Under every rule a state whose log density is NaN or \`+Inf\` counts as one at
\`-Inf\`: it is never drawn, and the trajectory ends there as a divergence. A
chain that starts at one leaves it with the first state whose log density is
finite, if the gradient at the start is finite.

\`pieces\` are the texts of the method, as [\`nuts_pieces\`](@ref) gives them, in
place of those of \`rule\`. They say which rule they are of. With pieces of
\`:dynamichmc\` or \`:stan\`, leave \`rule\` out: beside Stan&#39;s pieces,
\`rule=:dynamichmc\` written out is refused. Give pieces of \`:blackjax\` together
with \`rule=:blackjax\`.
The output \`acceptance_rate\` is the mean acceptance probability of the visited
leaves. Under \`:dynamichmc\` and \`:stan\` it is at most 1, as in DynamicHMC. Under
\`:blackjax\` it is BlackJAX&#39;s quotient, which can exceed 1 by a few units in the
last place.
With recording enabled the leaf tape starts at the initial point, followed
by leapfrog evaluation order. Its valid prefix has \`n_states + 1\` rows.

\`observers\` are states that listen at the points \`observe_initial!\` and \`observe_leaf!\` of the transition
(manual: &quot;Adding code to a sampler&quot;). They run in the order given, write only their own fields, and leave
the draws as they are. \`inputs\` gives an example of every input that an observer names in its header and
the method does not have, by name, as in \`inputs=(; limit=0.5)\`. A floating-point example takes
\`float_type\`. A value given later, as \`reactive_nuts_state(method; ..., inputs=(; limit=0.25))\`, takes the
example&#39;s type: a real number for a floating-point input, an integer for an integer, a flag for a flag,
an array of as many dimensions for an array. Any other value is refused, and a whole floating-point
number such as \`2.0\` is no integer. \`rule\` is also a [\`NUTSRule\`](@ref).

\`axes\` says what the axes of an array in \`inputs\` follow, by name and with one word for each axis, as in
\`inputs=(; eye=ones(1, 1)), axes=(; eye=(:dimension, :dimension))\`. The words are \`:dimension\` for the length of
the position, \`:max_depth\` for the depth limit and \`:own\` for a size of the array&#39;s own. On an axis with one of the
first two words the number of entries of the example does not count, and a value given later that has another number
there is refused. An array that \`axes\` does not name has sizes of its own, and two axes with one number of entries in
the examples count as one size. An axis with \`:own\` has the size of the value that a state is given, whatever its
example has there. Where a text combines such an axis with another, as \`observed .- table * z.position\` does for
\`table\` given as \`(:own, :dimension)\`, the two have to agree in the examples and in every state, and the method is
built by the numbers of the examples on every axis with \`:own\` (manual: &quot;Adding code to a sampler&quot;).

With \`randomness=nuts_randomness(:stream)\` the method draws its own random numbers. It then takes the chain&#39;s
key, one integer, and the number of the transition, \`chain_key\` and \`transition\`, in place of \`key\`, and
returns \`transition\` one higher. See [\`nuts_randomness\`](@ref).
&quot;&quot;&quot;
function reactive_nuts_method(; value_and_gradient=nothing, logdensity=nothing, ad_backend=nothing,
        rule=nothing, metric=:diagonal,
        float_type::Type{T}=Float64, randomness=nuts_randomness(), record_leaves=false,
        pieces=nothing, layers=(), observers=(), inputs=(;), axes=(;)) where {T&lt;:AbstractFloat}
    target = _method_target(&quot;reactive_nuts_method&quot;, value_and_gradient, logdensity, ad_backend, T, nothing)
    # \`rule\` left out is DynamicHMC&#39;s (\`_nuts_asked\`).
    _nuts_method(T, target, _nuts_asked(rule, pieces), metric, randomness, record_leaves, pieces,
        layers, observers, inputs, axes)
end
# \`value_and_gradient\` holds the type of the user&#39;s function, and so do the
# bindings made of it. Here they stand before a \`;\` and are taken as
# \`@nospecialize\` (\`_standard_transition\`, \`test/builder_new_target.jl\`). Of the
# code that builds a NUTS method, Julia compiles for a new target the two
# methods of \`reactive_nuts_method\` above, which hand the keywords on, the
# \`rule\` as it was asked for (\`_nuts_asked\`, which takes nothing of a target).
Base.@nospecializeinfer function _nuts_method(::Type{T}, @nospecialize(value_and_gradient), rule, metric,
        @nospecialize(randomness), record_leaves, @nospecialize(pieces), @nospecialize(layers),
        @nospecialize(observers), @nospecialize(inputs), @nospecialize(axes)) where {T&lt;:AbstractFloat}
    family = nuts_family(rule)
    metric in (:diagonal, :dense) || throw(ArgumentError(&quot;unknown metric $metric&quot;))
    # \`rule\` may be a \`NUTSRule\`; \`observers\` extend the method, and so do
    # \`layers\`, which are not public (kernel_extensions.jl); \`inputs\` gives an
    # example of every input they add, as in \`inputs=(; limit=0.5)\`. A
    # floating-point example takes \`float_type\`, on every target (\`_examples\`);
    # an integer stays an integer. \`pieces\` takes the texts with what \`merge\`
    # added to them. No example has a name that the method has (\`_add_inputs!\`,
    # \`_check_added\`). \`axes\` says what the axes of an added array follow.
    added = _examples(T, inputs)
    declared = _declared_axes(added, axes)
    extended = _nuts_extended(rule, pieces, layers, observers, added)
    # With a stream the transition runs under a driver of its own, which makes
    # its key. The texts of every other method stay as they are.
    stream = _draws_from_stream(randomness)
    driver, entry, chain = stream ? ((_nuts_chain_step,), :chain_step!, _NUTS_CHAIN) : ((), :step!, (;))
    pieces = _nuts_method_pieces(rule, metric, driver; pieces, layers, observers, added=keys(added))
    source(example, added) = _nuts_source(T, metric, record_leaves; example, chain, added)
    _nuts_from(_NUTSBuild(metric, source, pieces, entry,
            _nuts_bindings(T, family, metric, value_and_gradient, _nuts_draws(randomness, T, metric)),
        _nuts_constants(family, metric; record=record_leaves, observe=_listens(pieces),
            zero_turns=_zero_turns(pieces, family)),
        (; point=_POINT), ()), added, extended, declared)
end
</code></pre></details></div><div data-backend-pane="julia" data-label="Generated Julia"><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (rho_buffer .</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (half_sum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> waiting_sum) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> waiting_first)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">turns_73_inner </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (turns_73_inner_buffer .</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (waiting_first </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> momentum) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">./</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">turns_73_v_a </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (turns_73_v_a_buffer .</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> inverse_mass </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> waiting_first)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">turns_73_result </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(turns_73_v_a, turns_73_inner) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(velocity, turns_73_inner) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span></code></pre></div><details class="kernel-full-source"><summary>Complete generated Julia transition</summary><a href="/ReactiveKernelMethods.jl/dev/files/generated/samplers/julia/nuts.jl" download="nuts.jl">Download nuts.jl</a><pre tabindex="0" aria-label="nuts.jl"><code>((ws, out, oracle, args)-&gt;begin
        local joint8, momentum, expanding, tree_first, tree_sum, half_size, forward, subtree_key, choice_key, signed_step, count, index, more, loop_leaf, drift_velocity, energy_error, unusable, log_accept, condition1, probability, take, height, condition2, waiting_first, waiting_sum, rho, turns_73_inner, turns_73_v_a, turns_73_result, condition3, condition4, log_switch, turns_79_inner, turns_79_v_a, turns_79_result, far_turn, turns_83_inner, turns_83_v_a, turns_83_result
        local momentum0_buffer = ws.banks.momentum0_buffer
        local velocity_buffer = ws.banks.velocity_buffer
        local left_position_buffer = ws.banks.left_position_buffer
        local left_momentum_buffer = ws.banks.left_momentum_buffer
        local left_gradient_buffer = ws.banks.left_gradient_buffer
        local right_position_buffer = ws.banks.right_position_buffer
        local right_momentum_buffer = ws.banks.right_momentum_buffer
        local right_gradient_buffer = ws.banks.right_gradient_buffer
        local proposal_position_buffer = ws.banks.proposal_position_buffer
        local proposal_gradient_buffer = ws.banks.proposal_gradient_buffer
        local candidate_position_buffer = ws.banks.candidate_position_buffer
        local candidate_gradient_buffer = ws.banks.candidate_gradient_buffer
        local total_buffer = ws.banks.total_buffer
        local half_sum_buffer = ws.banks.half_sum_buffer
        local position_buffer = ws.banks.position_buffer
        local momentum_buffer = ws.banks.momentum_buffer
        local gradient_buffer = ws.banks.gradient_buffer
        local drift_velocity_buffer = ws.banks.drift_velocity_buffer
        local joint8_buffer = ws.banks.joint8_buffer
        local tree_first_buffer = ws.banks.tree_first_buffer
        local tree_sum_buffer = ws.banks.tree_sum_buffer
        local waiting_first_buffer = ws.banks.waiting_first_buffer
        local waiting_sum_buffer = ws.banks.waiting_sum_buffer
        local rho_buffer = ws.banks.rho_buffer
        local turns_73_inner_buffer = ws.banks.turns_73_inner_buffer
        local turns_73_v_a_buffer = ws.banks.turns_73_v_a_buffer
        local pending_first_buffer = ws.banks.pending_first_buffer
        local pending_sum_buffer = ws.banks.pending_sum_buffer
        local turns_79_inner_buffer = ws.banks.turns_79_inner_buffer
        local turns_79_v_a_buffer = ws.banks.turns_79_v_a_buffer
        local turns_83_inner_buffer = ws.banks.turns_83_inner_buffer
        local turns_83_v_a_buffer = ws.banks.turns_83_v_a_buffer
        key = args[1]
        position = args[2]
        inverse_mass = args[3]
        control = args[4]
        step_size = args[5]
        max_depth = args[6]
        divergence_threshold = args[7]
        pending_first = args[8]
        pending_sum = args[9]
        logdensity = args[10]
        gradient = args[11]
        local input_leaves = _julia_data_leaves((args[3],))
        (momentum0, tree_key) = _julia_results!((momentum0_buffer, nothing), ws.kernels.momentum_and_tree((momentum0_buffer, nothing), key, position, inverse_mass), input_leaves, ())
        velocity = (velocity_buffer .= inverse_mass .* momentum0)
        energy = dot(momentum0, velocity) / 2 - logdensity
        without_density = isnan(energy) | (logdensity == oftype(logdensity, Inf))
        energy0 = ifelse(without_density, oftype(energy, Inf), energy)
        (left_position, left_momentum, left_logdensity, left_gradient) = (_julia_store!(left_position_buffer, position), _julia_keep!(left_momentum_buffer, momentum0, input_leaves, ()), logdensity, _julia_store!(left_gradient_buffer, gradient))
        (right_position, right_momentum, right_logdensity, right_gradient) = (_julia_store!(right_position_buffer, position), _julia_keep!(right_momentum_buffer, momentum0, input_leaves, ()), logdensity, _julia_store!(right_gradient_buffer, gradient))
        (proposal_position, proposal_logdensity, proposal_gradient, proposal_energy) = (_julia_store!(proposal_position_buffer, position), logdensity, _julia_store!(proposal_gradient_buffer, gradient), energy)
        (candidate_position, candidate_logdensity, candidate_gradient, candidate_energy) = (_julia_store!(candidate_position_buffer, position), logdensity, _julia_store!(candidate_gradient_buffer, gradient), energy)
        total = _julia_keep!(total_buffer, momentum0, input_leaves, ())
        half_sum = _julia_keep!(half_sum_buffer, momentum0, input_leaves, ())
        weight = zero(step_size)
        sum_log_accept = oftype(step_size, -Inf)
        half_weight = zero(step_size)
        half_accept = zero(step_size)
        n_states = 0
        num_doublings = 0
        diverged = false
        turning = false
        while true
            expanding = ((num_doublings &lt; max_depth) &amp; !diverged) &amp; !turning
            expanding || break
            half_size = 2 ^ num_doublings
            (forward, subtree_key, choice_key) = _julia_results!((nothing, nothing, nothing), ws.kernels.doubling(tree_key, num_doublings))
            signed_step = ifelse(forward, step_size, -step_size)
            if forward
                (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, right_position), _julia_keep!(momentum_buffer, right_momentum, input_leaves, ()), right_logdensity, _julia_store!(gradient_buffer, right_gradient))
            else
                (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, left_position), _julia_keep!(momentum_buffer, left_momentum, input_leaves, ()), left_logdensity, _julia_store!(gradient_buffer, left_gradient))
            end
            count = max((half_size - 1) + 1, 0)
            index = 0
            more = index &lt; count
            while true
                more || break
                index = index + 1
                more = index &lt; count
                loop_leaf = index - 1
                momentum = (momentum_buffer .= momentum .+ (signed_step / 2) .* gradient)
                drift_velocity = (drift_velocity_buffer .= inverse_mass .* momentum)
                position = (position_buffer .= position .+ signed_step .* drift_velocity)
                joint8 = _julia_store!(joint8_buffer, (_oracle_value!(oracle, ws.oracle_frames[1], joint8_buffer[2], position, control)::Float64, joint8_buffer[2]))
                gradient = _julia_store!(gradient_buffer, joint8[2])
                momentum = (momentum_buffer .= momentum .+ (signed_step / 2) .* gradient)
                n_states = n_states + 1
                velocity = (velocity_buffer .= inverse_mass .* momentum)
                logdensity = joint8[1]
                energy = dot(momentum, velocity) / 2 - logdensity
                energy_error = energy0 - energy
                unusable = isnan(energy_error) | (logdensity == oftype(logdensity, Inf))
                energy_error = ifelse(unusable, oftype(energy_error, -Inf), energy_error)
                log_accept = min(energy_error, zero(energy_error))
                diverged = energy_error &lt; -divergence_threshold
                condition1 = loop_leaf == 0
                if condition1
                    (candidate_position, candidate_logdensity, candidate_gradient, candidate_energy) = (_julia_store!(candidate_position_buffer, position), logdensity, _julia_store!(candidate_gradient_buffer, gradient), energy)
                    half_weight = energy_error
                    half_accept = log_accept
                    half_sum = _julia_store!(half_sum_buffer, momentum)
                else
                    probability = inv(one(half_weight) + exp(half_weight - energy_error))
                    take = _julia_store!(nothing, ws.kernels.choose_leaf(subtree_key, loop_leaf, probability))
                    if take
                        (candidate_position, candidate_logdensity, candidate_gradient, candidate_energy) = (_julia_store!(candidate_position_buffer, position), logdensity, _julia_store!(candidate_gradient_buffer, gradient), energy)
                    end
                    half_weight = _julia_store!(nothing, LogExpFunctions.logaddexp(half_weight, energy_error))
                    half_accept = _julia_store!(nothing, LogExpFunctions.logaddexp(half_accept, log_accept))
                    half_sum = (half_sum_buffer .= half_sum .+ momentum)
                end
                (tree_first, tree_sum) = (_julia_store!(tree_first_buffer, momentum), _julia_store!(tree_sum_buffer, half_sum))
                height = 0
                while true
                    condition2 = isodd(loop_leaf &gt;&gt; height) &amp; !turning
                    condition2 || break
                    waiting_first = _julia_store!(waiting_first_buffer, ws.kernels.compute_waiting_first(pending_first, height))
                    waiting_sum = _julia_store!(waiting_sum_buffer, ws.kernels.compute_waiting_sum(pending_sum, height))
                    rho = (rho_buffer .= (half_sum .- waiting_sum) .+ waiting_first)
                    turns_73_inner = (turns_73_inner_buffer .= rho .- (waiting_first .+ momentum) ./ 2)
                    turns_73_v_a = (turns_73_v_a_buffer .= inverse_mass .* waiting_first)
                    turns_73_result = (dot(turns_73_v_a, turns_73_inner) &lt;= 0) | (dot(velocity, turns_73_inner) &lt;= 0)
                    turning = turns_73_result
                    (tree_first, tree_sum) = (_julia_store!(tree_first_buffer, waiting_first), _julia_store!(tree_sum_buffer, waiting_sum))
                    height = height + 1
                end
                pending_first = _julia_store!(pending_first_buffer, begin
                            ws.kernels.compute_pending_first(pending_first_buffer, pending_first, height, tree_first)
                            pending_first_buffer
                        end)
                pending_sum = _julia_store!(pending_sum_buffer, begin
                            ws.kernels.compute_pending_sum(pending_sum_buffer, pending_sum, height, tree_sum)
                            pending_sum_buffer
                        end)
                condition3 = diverged | turning
                if condition3
                    more = false
                end
            end
            sum_log_accept = _julia_store!(nothing, LogExpFunctions.logaddexp(sum_log_accept, half_accept))
            condition4 = !diverged &amp; !turning
            if condition4
                log_switch = min(half_weight - weight, zero(weight))
                probability = exp(log_switch)
                take = _julia_store!(nothing, ws.kernels.choose_doubling(choice_key, probability))
                if take
                    (proposal_position, proposal_logdensity, proposal_gradient, proposal_energy) = (_julia_store!(proposal_position_buffer, candidate_position), candidate_logdensity, _julia_store!(proposal_gradient_buffer, candidate_gradient), candidate_energy)
                end
                weight = _julia_store!(nothing, LogExpFunctions.logaddexp(weight, half_weight))
            end
            total = (total_buffer .= total .+ half_sum)
            if forward
                turns_79_inner = (turns_79_inner_buffer .= total .- (left_momentum .+ momentum) ./ 2)
                turns_79_v_a = (turns_79_v_a_buffer .= inverse_mass .* left_momentum)
                velocity = (velocity_buffer .= inverse_mass .* momentum)
                turns_79_result = (dot(turns_79_v_a, turns_79_inner) &lt;= 0) | (dot(velocity, turns_79_inner) &lt;= 0)
                far_turn = turns_79_result
                (right_position, right_momentum, right_logdensity, right_gradient) = (_julia_store!(right_position_buffer, position), _julia_keep!(right_momentum_buffer, momentum, input_leaves, ()), logdensity, _julia_store!(right_gradient_buffer, gradient))
            else
                turns_83_inner = (turns_83_inner_buffer .= total .- (right_momentum .+ momentum) ./ 2)
                turns_83_v_a = (turns_83_v_a_buffer .= inverse_mass .* right_momentum)
                velocity = (velocity_buffer .= inverse_mass .* momentum)
                turns_83_result = (dot(turns_83_v_a, turns_83_inner) &lt;= 0) | (dot(velocity, turns_83_inner) &lt;= 0)
                far_turn = turns_83_result
                (left_position, left_momentum, left_logdensity, left_gradient) = (_julia_store!(left_position_buffer, position), _julia_keep!(left_momentum_buffer, momentum, input_leaves, ()), logdensity, _julia_store!(left_gradient_buffer, gradient))
            end
            turning = turning | far_turn
            num_doublings = num_doublings + 1
        end
        (position, logdensity, gradient, energy) = (_julia_store!(position_buffer, proposal_position), proposal_logdensity, _julia_store!(gradient_buffer, proposal_gradient), proposal_energy)
        depth = num_doublings
        acceptance_rate = exp(sum_log_accept) / n_states
        return _julia_outputs!(ws.outputs, out, (position, logdensity, gradient, energy, momentum0, n_states, depth, num_doublings, diverged, turning, acceptance_rate, left_position, left_momentum, left_logdensity, left_gradient, right_position, right_momentum, right_logdensity, right_gradient))
    end)
</code></pre></details></div><div data-backend-pane="jax" data-label="Generated JAX"><div class="language-python" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">python</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> half_sum_array_2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> waiting_sum_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> waiting_first_array</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">turns_73_inner </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (waiting_first_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> momentum) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">turns_73_v_a </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> inverse_mass_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> waiting_first_array</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">turns_73_result </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray((jnp.vdot(turns_73_v_a, turns_73_inner) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (jnp.vdot(velocity_2, turns_73_inner) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">dtype</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">jnp.bool_)</span></span></code></pre></div><details class="kernel-full-source"><summary>Complete generated JAX module</summary><a href="/ReactiveKernelMethods.jl/dev/files/generated/samplers/jax/nuts.py" download="nuts.py">Download nuts.py</a><pre tabindex="0" aria-label="nuts.py"><code># Generated by ReactiveKernelMethods. Do not edit.
from __future__ import annotations
from types import SimpleNamespace
from collections import namedtuple

BINDINGS = (&quot;choose_doubling&quot;, &quot;choose_leaf&quot;, &quot;doubling&quot;, &quot;eval&quot;, &quot;momentum_and_tree&quot;,)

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

    INPUTS = (&quot;key&quot;, &quot;position&quot;, &quot;inverse_mass&quot;, &quot;control&quot;, &quot;step_size&quot;, &quot;max_depth&quot;, &quot;divergence_threshold&quot;, &quot;pending_first&quot;, &quot;pending_sum&quot;, &quot;logdensity&quot;, &quot;gradient&quot;,)
    OUTPUTS = (&quot;position&quot;, &quot;logdensity&quot;, &quot;gradient&quot;, &quot;energy&quot;, &quot;momentum0&quot;, &quot;n_states&quot;, &quot;depth&quot;, &quot;num_doublings&quot;, &quot;diverged&quot;, &quot;turning&quot;, &quot;acceptance_rate&quot;, &quot;left_position&quot;, &quot;left_momentum&quot;, &quot;left_logdensity&quot;, &quot;left_gradient&quot;, &quot;right_position&quot;, &quot;right_momentum&quot;, &quot;right_logdensity&quot;, &quot;right_gradient&quot;,)

    def transition(
        key, position, inverse_mass, control, step_size, max_depth, divergence_threshold,
        pending_first, pending_sum, logdensity, gradient,
    ):
        if not isinstance(max_depth, jax.core.Tracer) and not 1 &lt;= int(max_depth) &lt;= 62:
            raise ValueError(&quot;max_depth must be in 1:62&quot;)
        if isinstance(max_depth, jax.core.Tracer):
            checkify.debug_check(max_depth &lt;= jnp.shape(pending_first)[0], &quot;\`max_depth\` needs more entries in \`pending_first\` than the array has. The array was made for a smaller \`max_depth\`. Make a new state, or build again, with the larger one. In a state that you keep, write the larger arrays first and \`max_depth\` after them&quot;)
        elif int(max_depth) &gt; jnp.shape(pending_first)[0]:
            raise ValueError(&quot;\`max_depth\` is &quot; + str(int(max_depth)) + &quot; in this call, which needs &quot; + str(int(max_depth)) + &quot; entries in \`pending_first\`, and the array has &quot; + str(jnp.shape(pending_first)[0]) + &quot;. The array was made for a smaller \`max_depth\`. Make a new state, or build again, with the larger one. In a state that you keep, write the larger arrays first and \`max_depth\` after them&quot;)
        if isinstance(max_depth, jax.core.Tracer):
            checkify.debug_check(max_depth &lt;= jnp.shape(pending_sum)[0], &quot;\`max_depth\` needs more entries in \`pending_sum\` than the array has. The array was made for a smaller \`max_depth\`. Make a new state, or build again, with the larger one. In a state that you keep, write the larger arrays first and \`max_depth\` after them&quot;)
        elif int(max_depth) &gt; jnp.shape(pending_sum)[0]:
            raise ValueError(&quot;\`max_depth\` is &quot; + str(int(max_depth)) + &quot; in this call, which needs &quot; + str(int(max_depth)) + &quot; entries in \`pending_sum\`, and the array has &quot; + str(jnp.shape(pending_sum)[0]) + &quot;. The array was made for a smaller \`max_depth\`. Make a new state, or build again, with the larger one. In a state that you keep, write the larger arrays first and \`max_depth\` after them&quot;)
        (momentum0, tree_key) = _outputs(callbacks.momentum_and_tree(key, position, inverse_mass), 2)
        momentum = momentum0
        momentum0 = momentum
        inverse_mass_array = jnp.asarray(inverse_mass)
        momentum_array = jnp.asarray(momentum)
        velocity = inverse_mass_array * momentum_array
        energy = jnp.asarray(jnp.vdot(momentum_array, velocity) / 2 - logdensity, dtype=jnp.float64)
        without_density = jnp.asarray(jnp.isnan(energy) | (logdensity == jnp.inf), dtype=jnp.bool_)
        energy0 = jnp.asarray(jnp.where(without_density, jnp.inf, energy), dtype=jnp.float64)
        (left_position, left_momentum, left_logdensity, left_gradient) = (position, momentum, logdensity, gradient)
        (right_position, right_momentum, right_logdensity, right_gradient) = (left_position, left_momentum, left_logdensity, left_gradient)
        (proposal_position, proposal_logdensity, proposal_gradient, proposal_energy) = (position, logdensity, gradient, energy)
        (candidate_position, candidate_logdensity, candidate_gradient, candidate_energy) = (proposal_position, proposal_logdensity, proposal_gradient, proposal_energy)
        total = momentum0
        half_sum = momentum0
        weight = jnp.asarray(jnp.zeros_like(step_size), dtype=jnp.float64)
        sum_log_accept = jnp.asarray(-jnp.inf, dtype=jnp.float64)
        half_weight = jnp.asarray(jnp.zeros_like(step_size), dtype=jnp.float64)
        half_accept = jnp.asarray(jnp.zeros_like(step_size), dtype=jnp.float64)
        n_states = _scalar_like(0, None)
        num_doublings = _scalar_like(0, None)
        diverged = _scalar_like(False, None)
        turning = _scalar_like(False, None)
        def test_expanding(carry):
            (
                num_doublings, diverged, turning, left_position, left_momentum,
                left_logdensity, left_gradient, right_position, right_momentum,
                right_logdensity, right_gradient, proposal_position, proposal_logdensity,
                proposal_gradient, proposal_energy, candidate_position, candidate_logdensity,
                candidate_gradient, candidate_energy, total, half_sum, pending_first,
                pending_sum, weight, sum_log_accept, half_weight, half_accept, n_states,
            ) = carry
            expanding = jnp.asarray((num_doublings &lt; max_depth) &amp; jnp.logical_not(diverged) &amp; jnp.logical_not(turning), dtype=jnp.bool_)
            return (
                expanding, num_doublings, diverged, turning, left_position, left_momentum,
                left_logdensity, left_gradient, right_position, right_momentum,
                right_logdensity, right_gradient, proposal_position, proposal_logdensity,
                proposal_gradient, proposal_energy, candidate_position, candidate_logdensity,
                candidate_gradient, candidate_energy, total, half_sum, pending_first,
                pending_sum, weight, sum_log_accept, half_weight, half_accept, n_states,
            )
        def advance_expanding(carry_2):
            (
                expanding, num_doublings, diverged, turning, left_position, left_momentum,
                left_logdensity, left_gradient, right_position, right_momentum,
                right_logdensity, right_gradient, proposal_position, proposal_logdensity,
                proposal_gradient, proposal_energy, candidate_position, candidate_logdensity,
                candidate_gradient, candidate_energy, total, half_sum, pending_first,
                pending_sum, weight, sum_log_accept, half_weight, half_accept, n_states,
            ) = carry_2
            half_size = _kernel_half_size(num_doublings)
            (forward, subtree_key, choice_key) = _outputs(callbacks.doubling(tree_key, num_doublings), 3)
            signed_step = jnp.asarray(jnp.where(forward, step_size, -step_size), dtype=jnp.float64)
            def when_forward():
                (position_2, momentum_2, logdensity_2, gradient_2) = (right_position, right_momentum, right_logdensity, right_gradient)
                return (position_2, logdensity_2, gradient_2, momentum_2)
            def unless_forward():
                (position_3, momentum_3, logdensity_3, gradient_3) = (left_position, left_momentum, left_logdensity, left_gradient)
                return (position_3, logdensity_3, gradient_3, momentum_3)
            (position_4, logdensity_4, gradient_4, momentum_4) = jax.lax.cond(_boolean(forward), when_forward, unless_forward)
            count = jnp.asarray(jnp.maximum(half_size - 1 + 1, 0), dtype=jnp.int64)
            index = _scalar_like(0, None)
            more = jnp.asarray(index &lt; count, dtype=jnp.bool_)
            def test_more(carry_3):
                (
                    more, position, logdensity, gradient, momentum, diverged, turning,
                    candidate_position, candidate_logdensity, candidate_gradient,
                    candidate_energy, half_sum, pending_first, pending_sum, half_weight,
                    half_accept, n_states, index,
                ) = carry_3
                return (
                    more, position, logdensity, gradient, momentum, diverged, turning,
                    candidate_position, candidate_logdensity, candidate_gradient,
                    candidate_energy, half_sum, pending_first, pending_sum, half_weight,
                    half_accept, n_states, index,
                )
            def advance_more(carry_4):
                (
                    more, position, logdensity, gradient, momentum, diverged, turning,
                    candidate_position, candidate_logdensity, candidate_gradient,
                    candidate_energy, half_sum, pending_first, pending_sum, half_weight,
                    half_accept, n_states, index,
                ) = carry_4
                index = jnp.asarray(index + 1, dtype=jnp.int64)
                more = jnp.asarray(index &lt; count, dtype=jnp.bool_)
                loop_leaf = jnp.asarray(index - 1, dtype=jnp.int64)
                momentum_array_2 = jnp.asarray(momentum)
                gradient_array = jnp.asarray(gradient)
                momentum = momentum_array_2 + signed_step / 2 * gradient_array
                drift_velocity = inverse_mass_array * momentum
                position_array = jnp.asarray(position)
                position = position_array + signed_step * drift_velocity
                joint8 = callbacks.eval(position, control)
                gradient = _kernel_gradient(_record_input(joint8, ((0, None), (1, None))))
                gradient_array_2 = jnp.asarray(gradient)
                momentum = momentum + signed_step / 2 * gradient_array_2
                n_states = jnp.asarray(n_states + 1, dtype=jnp.int64)
                velocity_2 = inverse_mass_array * momentum
                logdensity = _kernel_logdensity(_record_input(joint8, ((0, None), (1, None))))
                energy_2 = jnp.asarray(jnp.vdot(momentum, velocity_2) / 2 - logdensity, dtype=jnp.float64)
                energy_error = jnp.asarray(energy0 - energy_2, dtype=jnp.float64)
                unusable = jnp.asarray(jnp.isnan(energy_error) | (logdensity == jnp.inf), dtype=jnp.bool_)
                energy_error = jnp.asarray(jnp.where(unusable, -jnp.inf, energy_error), dtype=jnp.float64)
                log_accept = jnp.asarray(jnp.minimum(energy_error, jnp.zeros_like(energy_error)), dtype=jnp.float64)
                diverged = jnp.asarray(energy_error &lt; -divergence_threshold, dtype=jnp.bool_)
                condition1 = jnp.asarray(loop_leaf == 0, dtype=jnp.bool_)
                def when_condition1():
                    (
                        candidate_position_2, candidate_logdensity_2, candidate_gradient_2,
                        candidate_energy_2,
                    ) = (position, logdensity, gradient, energy_2)
                    half_weight_2 = energy_error
                    half_accept_2 = log_accept
                    half_sum_2 = momentum
                    return (
                        candidate_position_2, candidate_logdensity_2, candidate_gradient_2,
                        candidate_energy_2, half_sum_2, half_weight_2, half_accept_2,
                    )
                def unless_condition1():
                    probability = jnp.asarray(jnp.ones_like(jnp.ones_like(half_weight) + jnp.exp(half_weight - energy_error)) / (jnp.ones_like(half_weight) + jnp.exp(half_weight - energy_error)), dtype=jnp.float64)
                    take = callbacks.choose_leaf(subtree_key, loop_leaf, probability)
                    def when_take():
                        (
                            candidate_position_3, candidate_logdensity_3,
                            candidate_gradient_3, candidate_energy_3,
                        ) = (position, logdensity, gradient, energy_2)
                        return (
                            candidate_position_3, candidate_logdensity_3,
                            candidate_gradient_3, candidate_energy_3,
                        )
                    def unless_take():
                        return (
                            candidate_position, candidate_logdensity, candidate_gradient,
                            candidate_energy,
                        )
                    (
                        candidate_position_4, candidate_logdensity_4, candidate_gradient_4,
                        candidate_energy_4,
                    ) = jax.lax.cond(_boolean(take), when_take, unless_take)
                    half_weight_3 = _kernel_half_weight(half_weight, energy_error)
                    half_accept_3 = _kernel_half_weight(half_accept, log_accept)
                    half_sum_array = jnp.asarray(half_sum)
                    half_sum_3 = half_sum_array + momentum
                    return (
                        candidate_position_4, candidate_logdensity_4, candidate_gradient_4,
                        candidate_energy_4, half_sum_3, half_weight_3, half_accept_3,
                    )
                (
                    candidate_position, candidate_logdensity, candidate_gradient,
                    candidate_energy, half_sum, half_weight, half_accept,
                ) = jax.lax.cond(_boolean(condition1), when_condition1, unless_condition1)
                (tree_first, tree_sum) = (momentum, half_sum)
                height = _scalar_like(0, None)
                def test_condition2(carry_5):
                    (turning, tree_first, tree_sum, height) = carry_5
                    condition2 = _kernel__condition2(loop_leaf, height, turning)
                    return (condition2, turning, tree_first, tree_sum, height)
                def advance_condition2(carry_6):
                    (condition2, turning, tree_first, tree_sum, height) = carry_6
                    waiting_first = _kernel_load_axis_1(pending_first, height)
                    waiting_sum = _kernel_load_axis_1(pending_sum, height)
                    half_sum_array_2 = jnp.asarray(half_sum)
                    waiting_sum_array = jnp.asarray(waiting_sum)
                    waiting_first_array = jnp.asarray(waiting_first)
                    rho = half_sum_array_2 - waiting_sum_array + waiting_first_array
                    turns_73_inner = rho - (waiting_first_array + momentum) / 2
                    turns_73_v_a = inverse_mass_array * waiting_first_array
                    turns_73_result = jnp.asarray((jnp.vdot(turns_73_v_a, turns_73_inner) &lt;= 0) | (jnp.vdot(velocity_2, turns_73_inner) &lt;= 0), dtype=jnp.bool_)
                    turning = turns_73_result
                    (tree_first, tree_sum) = (waiting_first, waiting_sum)
                    height = jnp.asarray(height + 1, dtype=jnp.int64)
                    return test_condition2((turning, tree_first, tree_sum, height))
                (condition2, turning, tree_first, tree_sum, height) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_condition2, test_condition2((turning, tree_first, tree_sum, height)))
                pending_first = _kernel_store_axis_1(pending_first, height, tree_first)
                pending_sum = _kernel_store_axis_1(pending_sum, height, tree_sum)
                condition3 = jnp.asarray(diverged | turning, dtype=jnp.bool_)
                def when_condition3():
                    more_2 = _scalar_like(False, more)
                    return (more_2,)
                def unless_condition3():
                    return (more,)
                (more,) = jax.lax.cond(_boolean(condition3), when_condition3, unless_condition3)
                return test_more((
                    more, position, logdensity, gradient, momentum, diverged, turning,
                    candidate_position, candidate_logdensity, candidate_gradient,
                    candidate_energy, half_sum, pending_first, pending_sum, half_weight,
                    half_accept, n_states, index,
                ))
            (
                more, position_4, logdensity_4, gradient_4, momentum_4, diverged, turning,
                candidate_position, candidate_logdensity, candidate_gradient,
                candidate_energy, half_sum, pending_first, pending_sum, half_weight,
                half_accept, n_states, index,
            ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_more, test_more((
                more, position_4, logdensity_4, gradient_4, momentum_4, diverged, turning,
                candidate_position, candidate_logdensity, candidate_gradient,
                candidate_energy, half_sum, pending_first, pending_sum, half_weight,
                half_accept, n_states, index,
            )))
            sum_log_accept = _kernel_half_weight(sum_log_accept, half_accept)
            condition4 = jnp.asarray(jnp.logical_not(diverged) &amp; jnp.logical_not(turning), dtype=jnp.bool_)
            def when_condition4():
                log_switch = jnp.asarray(jnp.minimum(half_weight - weight, jnp.zeros_like(weight)), dtype=jnp.float64)
                probability = jnp.asarray(jnp.exp(log_switch), dtype=jnp.float64)
                take = callbacks.choose_doubling(choice_key, probability)
                def when_take_2():
                    (
                        proposal_position_2, proposal_logdensity_2, proposal_gradient_2,
                        proposal_energy_2,
                    ) = (
                        candidate_position, candidate_logdensity, candidate_gradient,
                        candidate_energy,
                    )
                    return (
                        proposal_position_2, proposal_logdensity_2, proposal_gradient_2,
                        proposal_energy_2,
                    )
                def unless_take_2():
                    return (
                        proposal_position, proposal_logdensity, proposal_gradient,
                        proposal_energy,
                    )
                (
                    proposal_position_3, proposal_logdensity_3, proposal_gradient_3,
                    proposal_energy_3,
                ) = jax.lax.cond(_boolean(take), when_take_2, unless_take_2)
                weight_2 = _kernel_half_weight(weight, half_weight)
                return (
                    proposal_position_3, proposal_logdensity_3, proposal_gradient_3,
                    proposal_energy_3, weight_2,
                )
            def unless_condition4():
                return (
                    proposal_position, proposal_logdensity, proposal_gradient,
                    proposal_energy, weight,
                )
            (
                proposal_position, proposal_logdensity, proposal_gradient, proposal_energy,
                weight,
            ) = jax.lax.cond(_boolean(condition4), when_condition4, unless_condition4)
            total_array = jnp.asarray(total)
            half_sum_array_3 = jnp.asarray(half_sum)
            total = total_array + half_sum_array_3
            def when_forward_2():
                left_momentum_array = jnp.asarray(left_momentum)
                momentum_4_array = jnp.asarray(momentum_4)
                turns_79_inner = total - (left_momentum_array + momentum_4_array) / 2
                turns_79_v_a = inverse_mass_array * left_momentum_array
                velocity_3 = inverse_mass_array * momentum_4_array
                turns_79_result = jnp.asarray((jnp.vdot(turns_79_v_a, turns_79_inner) &lt;= 0) | (jnp.vdot(velocity_3, turns_79_inner) &lt;= 0), dtype=jnp.bool_)
                far_turn = turns_79_result
                (right_position_2, right_momentum_2, right_logdensity_2, right_gradient_2) = (position_4, momentum_4, logdensity_4, gradient_4)
                return (
                    left_position, left_momentum, left_logdensity, left_gradient,
                    right_position_2, right_momentum_2, right_logdensity_2, right_gradient_2,
                    far_turn,
                )
            def unless_forward_2():
                right_momentum_array = jnp.asarray(right_momentum)
                momentum_4_array_2 = jnp.asarray(momentum_4)
                turns_83_inner = total - (right_momentum_array + momentum_4_array_2) / 2
                turns_83_v_a = inverse_mass_array * right_momentum_array
                velocity_4 = inverse_mass_array * momentum_4_array_2
                turns_83_result = jnp.asarray((jnp.vdot(turns_83_v_a, turns_83_inner) &lt;= 0) | (jnp.vdot(velocity_4, turns_83_inner) &lt;= 0), dtype=jnp.bool_)
                far_turn = turns_83_result
                (left_position_2, left_momentum_2, left_logdensity_2, left_gradient_2) = (position_4, momentum_4, logdensity_4, gradient_4)
                return (
                    left_position_2, left_momentum_2, left_logdensity_2, left_gradient_2,
                    right_position, right_momentum, right_logdensity, right_gradient,
                    far_turn,
                )
            (
                left_position, left_momentum, left_logdensity, left_gradient, right_position,
                right_momentum, right_logdensity, right_gradient, far_turn,
            ) = jax.lax.cond(_boolean(forward), when_forward_2, unless_forward_2)
            turning = jnp.asarray(turning | far_turn, dtype=jnp.bool_)
            num_doublings = jnp.asarray(num_doublings + 1, dtype=jnp.int64)
            return test_expanding((
                num_doublings, diverged, turning, left_position, left_momentum,
                left_logdensity, left_gradient, right_position, right_momentum,
                right_logdensity, right_gradient, proposal_position, proposal_logdensity,
                proposal_gradient, proposal_energy, candidate_position, candidate_logdensity,
                candidate_gradient, candidate_energy, total, half_sum, pending_first,
                pending_sum, weight, sum_log_accept, half_weight, half_accept, n_states,
            ))
        (
            expanding, num_doublings, diverged, turning, left_position, left_momentum,
            left_logdensity, left_gradient, right_position, right_momentum, right_logdensity,
            right_gradient, proposal_position, proposal_logdensity, proposal_gradient,
            proposal_energy, candidate_position, candidate_logdensity, candidate_gradient,
            candidate_energy, total, half_sum, pending_first, pending_sum, weight,
            sum_log_accept, half_weight, half_accept, n_states,
        ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_expanding, test_expanding((
            num_doublings, diverged, turning, left_position, left_momentum, left_logdensity,
            left_gradient, right_position, right_momentum, right_logdensity, right_gradient,
            proposal_position, proposal_logdensity, proposal_gradient, proposal_energy,
            candidate_position, candidate_logdensity, candidate_gradient, candidate_energy,
            total, half_sum, pending_first, pending_sum, weight, sum_log_accept, half_weight,
            half_accept, n_states,
        )))
        (position, logdensity, gradient, energy) = (proposal_position, proposal_logdensity, proposal_gradient, proposal_energy)
        depth = num_doublings
        acceptance_rate = jnp.asarray(jnp.exp(sum_log_accept) / n_states, dtype=jnp.float64)
        return (
            position, logdensity, gradient, energy, momentum0, n_states, depth, num_doublings,
            diverged, turning, acceptance_rate, left_position, left_momentum, left_logdensity,
            left_gradient, right_position, right_momentum, right_logdensity, right_gradient,
        )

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
    from rkm_nuts_random import momentum_and_tree as default_momentum_and_tree
    callbacks.momentum_and_tree = bindings.get(&quot;momentum_and_tree&quot;, default_momentum_and_tree)

    def _build_kernel_half_size():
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


        def kernel(num_doublings: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`half_size\` from the inputs.&quot;&quot;&quot;
            _rk_check(jnp.all(((num_doublings &gt;= 0) | ((2 == 1) | (2 == -1)))), &quot;DomainError: cannot raise an integer to a negative power&quot;)
            half_size = jnp.power(2, jnp.where(num_doublings &lt; 0, num_doublings % 2, num_doublings))
            return jnp.asarray(half_size, dtype=jnp.int64)

        return kernel

    _kernel_half_size = _build_kernel_half_size()

    from rkm_nuts_random import doubling as default_doubling
    callbacks.doubling = bindings.get(&quot;doubling&quot;, default_doubling)

    from rkm_nuts import value_gradient as default_eval
    callbacks.eval = bindings.get(&quot;eval&quot;, default_eval)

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

    from rkm_nuts_random import choose_leaf as default_choose_leaf
    callbacks.choose_leaf = bindings.get(&quot;choose_leaf&quot;, default_choose_leaf)

    def _build_kernel_half_weight():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _rk_logaddexp(x, y):
            # log(exp(x) + exp(y)), as ReactiveKernels&#39; tie-exact logaddexp.
            tie = jnp.isinf(x) &amp; (x == y)
            first = x &gt;= y
            high = jnp.where(tie, 0.0, jnp.where(first, x, y))
            low = jnp.where(tie, 0.0, jnp.where(first, y, x))
            return jnp.where(tie, x, high + jnp.log1p(jnp.exp(low - high)))


        def kernel(a: ArrayLike, b: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`total\` from the inputs.&quot;&quot;&quot;
            total = _rk_logaddexp(a, b)
            return jnp.asarray(total, dtype=jnp.float64)

        return kernel

    _kernel_half_weight = _build_kernel_half_weight()

    def _build_kernel__condition2():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _rk_shift(x, n, kind, dtype):
            # Julia&#39;s \`x &lt;&lt; n\`, \`x &gt;&gt; n\` or \`x &gt;&gt;&gt; n\` (\`kind\`) of integers, \`x\` of
            # dtype \`dtype\`, elementwise. Every count is clipped below the width
            # before it is shifted by, so no shift is out of range.
            x = jnp.asarray(x, dtype=dtype)
            n = jnp.asarray(n)
            bits = jnp.iinfo(x.dtype).bits
            if jnp.issubdtype(n.dtype, jnp.signedinteger):
                negative = n &lt; 0
                # |n|, less one where n is negative: \`~n\` is \`-n - 1\`, which never overflows.
                m = jnp.where(negative, ~n, n)
                out = jnp.where(negative, m &gt;= bits - 1, m &gt;= bits)
                k = jnp.minimum(m, bits) + negative
            else:
                negative = jnp.zeros(jnp.shape(n), dtype=bool)
                out = n &gt;= bits
                k = jnp.minimum(n, bits)
            k = jnp.where(out, 0, k).astype(x.dtype)
            left = ~negative if kind == &quot;&lt;&lt;&quot; else negative
            shifted_left = jnp.where(out, 0, jnp.left_shift(x, k))
            if kind != &quot;&gt;&gt;&gt;&quot; and jnp.issubdtype(x.dtype, jnp.signedinteger):
                shifted_right = jnp.right_shift(x, jnp.where(out, bits - 1, k))
            else:
                # Unsigned bits shift in zeros.
                u = jnp.dtype(&quot;uint%d&quot; % bits)
                shifted_right = jnp.where(out, 0, jnp.right_shift(x.astype(u), k.astype(u)).astype(x.dtype))
            return jnp.where(left, shifted_left, shifted_right)


        def kernel(leaf: ArrayLike, height: ArrayLike, turning: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`result_1\` from the inputs.&quot;&quot;&quot;
            result_1 = (jnp.mod(_rk_shift(leaf, height, &quot;&gt;&gt;&quot;, jnp.int64), 2) != 0) &amp; jnp.logical_not(turning)
            return jnp.asarray(result_1, dtype=jnp.bool_)

        return kernel

    _kernel__condition2 = _build_kernel__condition2()

    def _kernel_load_axis_1(array, index):
        from jax.experimental import checkify
        index = jnp.asarray(index)
        if index.shape or not jnp.issubdtype(index.dtype, jnp.integer):
            raise TypeError(&#39;slice index must be a scalar integer&#39;)
        if jnp.iinfo(index.dtype).bits &lt; 32:
            index = index.astype(jnp.int32)
        axis = 0
        if axis &lt; 0 or axis &gt;= array.ndim:
            raise ValueError(&#39;indexed dimension exceeds the array rank&#39;)
        n = array.shape[axis]
        valid = (index &gt;= 0) &amp; (index &lt; n + 0)
        if isinstance(valid, jax.core.Tracer):
            checkify.debug_check(valid, &#39;slice index out of bounds&#39;)
        elif not bool(valid):
            raise IndexError(&#39;slice index out of bounds&#39;)
        shape = array.shape[:axis] + array.shape[axis + 1:]
        selection = (slice(None),) * axis + (index - 0,)
        return array[selection] if n else jnp.zeros(shape, dtype=array.dtype)
    def _kernel_store_axis_1(array, index, rhs):
        from jax.experimental import checkify
        index = jnp.asarray(index)
        if index.shape or not jnp.issubdtype(index.dtype, jnp.integer):
            raise TypeError(&#39;slice index must be a scalar integer&#39;)
        if jnp.iinfo(index.dtype).bits &lt; 32:
            index = index.astype(jnp.int32)
        axis = 0
        if axis &lt; 0 or axis &gt;= array.ndim:
            raise ValueError(&#39;indexed dimension exceeds the array rank&#39;)
        n = array.shape[axis]
        valid = (index &gt;= 0) &amp; (index &lt; n + 0)
        if isinstance(valid, jax.core.Tracer):
            checkify.debug_check(valid, &#39;slice index out of bounds&#39;)
        elif not bool(valid):
            raise IndexError(&#39;slice index out of bounds&#39;)
        shape = array.shape[:axis] + array.shape[axis + 1:]
        selection = (slice(None),) * axis + (index - 0,)
        if jnp.shape(rhs) != shape:
            raise ValueError(&#39;replacement slice shape&#39;)
        return array.at[selection].set(rhs) if n else array
    from rkm_nuts_random import choose_doubling as default_choose_doubling
    callbacks.choose_doubling = bindings.get(&quot;choose_doubling&quot;, default_choose_doubling)


    return SimpleNamespace(transition=transition, INPUTS=INPUTS, OUTPUTS=OUTPUTS)

_default = bind()
transition = _default.transition
INPUTS = _default.INPUTS
OUTPUTS = _default.OUTPUTS

from operator import index as _rk_index
import jax.numpy as jnp
TARGET_BINDING = &quot;eval&quot;
POSITION_DTYPE = jnp.float64
METRIC_NDIM = 1

def pack_inputs(key, position, logdensity, gradient, step_size, inverse_mass, control,
                max_depth, divergence_threshold):
    # The integer itself: a comparison of a \`jnp\` array is traced in a function that JAX traces, though its value is known.
    max_depth = _rk_index(max_depth)
    if not 1 &lt;= max_depth &lt;= 62:
        raise ValueError(&quot;max_depth must be in 1:62&quot;)
    if position.ndim != 1 or position.size == 0 or position.dtype != POSITION_DTYPE:
        raise ValueError(&quot;position must be a nonempty vector of the emitted precision&quot;)
    if gradient.shape != position.shape or gradient.dtype != position.dtype:
        raise ValueError(&quot;gradient must match position&quot;)
    d = position.shape[0]
    shape = (d,) if METRIC_NDIM == 1 else (d, d)
    if inverse_mass.shape != shape:
        raise ValueError(&quot;inverse mass shape differs from the emitted metric&quot;)
    zero = jnp.zeros((), dtype=position.dtype)
    counter = jnp.asarray(0)
    flag = jnp.asarray(False)
    step_size = jnp.asarray(step_size, dtype=position.dtype)
    inverse_mass = jnp.asarray(inverse_mass, dtype=position.dtype)
    logdensity = jnp.asarray(logdensity, dtype=position.dtype)
    divergence_threshold = jnp.asarray(divergence_threshold, dtype=position.dtype)
    if isinstance(key, tuple):
        momentum, directions, leaf_draws, doubling_draws = key
        if (momentum.shape != (d,) or directions.ndim != 1 or leaf_draws.ndim != 1
                or doubling_draws.ndim != 1 or directions.size &lt; max_depth
                or leaf_draws.size &lt; (1 &lt;&lt; max_depth) - 1 or doubling_draws.size &lt; max_depth):
            raise ValueError(&quot;injected momentum or draw tape has the wrong shape&quot;)
        leaf_key = (key[2], jnp.ones_like(counter))
        doubling_key = zero
    else:
        leaf_key = doubling_key = key
    return (
        key,  # key
        position,  # position
        inverse_mass,  # inverse_mass
        control,  # control
        step_size,  # step_size
        max_depth,  # max_depth
        divergence_threshold,  # divergence_threshold
        jnp.zeros((max_depth, d,), dtype=position.dtype),  # pending_first
        jnp.zeros((max_depth, d,), dtype=position.dtype),  # pending_sum
        logdensity,  # logdensity
        gradient,  # gradient
    )
</code></pre></details></div></div><p>The generated programs are those of the example below, which uses the BlackJAX rule and omits the leaf tape. They join the waiting subtrees in the loop of <code>join_pending!</code>. The Julia driver keeps the rows of <code>pending</code> in its prepared workspace. Both evaluate the joint target once per visited leaf when the starting density and gradient are supplied.</p><p>A transition returns the mean acceptance probability of its states as <code>acceptance_rate</code>. With <code>rule=:dynamichmc</code> and <code>rule=:stan</code> it is at most 1, as in DynamicHMC. With <code>rule=:blackjax</code> it is BlackJAX&#39;s quotient, which can exceed 1 by a few units in the last place.</p><h2 id="A-model-kernel-and-its-data" tabindex="-1">A model kernel and its data <a class="header-anchor" href="#A-model-kernel-and-its-data" aria-label="Permalink to “A model kernel and its data”">​</a></h2><p>For a linear regression with standard normal priors and unit observation variance, the log density is minus half the sum of the squared residuals and squared coefficients, up to a constant. The kernel returns this one number. The second input holds the design matrix and observations.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">using</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> ReactiveKernelMethods</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">using</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> ReactiveKernels</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> @kernel</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">using</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> DifferentiationInterface</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> AutoEnzyme</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> Enzyme</span></span></code></pre></div><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">const</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> Observed </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> NamedTuple{(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:x</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:y</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">),Tuple{Matrix{Float64},Vector{Float64}}}</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> declared</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(parameters</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">::</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Vector{Float64}</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, observed</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">::</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Observed</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    residual </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> observed</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">y </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> observed</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">x </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> parameters</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    log_posterior </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> -</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">sum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(abs2, residual) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> sum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(abs2, parameters)) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_posterior</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>Give the kernel to the method and the observations to the state. ReactiveKernels differentiates in the first input, holding the data fixed. The same method can start a second chain with another number of observations.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">method </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> reactive_nuts_method</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; logdensity</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">declared, ad_backend</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">AutoEnzyme</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">())</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">data </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (; x</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1.0</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0.1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">; </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1.0</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0.3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">; </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1.0</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0.8</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">], y</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">])</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">state </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> reactive_nuts_state</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(method; key</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">UInt64</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">11</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), position</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">zeros</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), control</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">data,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    step_size</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, inverse_mass</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">ones</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), max_depth</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">run!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(state, method)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">read!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(state, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:position</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">read!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(state, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:gradient</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span></code></pre></div><p>The method&#39;s <code>logdensity</code> is the kernel. A state&#39;s <code>logdensity</code> is the cached number at its position, supplied together with the gradient or evaluated by the method. For a kernel of the position alone, give the state <code>control=()</code>.</p><p><code>nuts_segment_method</code>, <code>nuts_step_size_search_method</code> and <code>nuts_advance_method</code> take the same two target keywords. Pass <code>control=data</code> to their prototype builders. For a portable leaf, pass the built method to <code>nuts_advance_kernel(method; logdensity=value, gradient, ...)</code>. The keyword there is the cached number.</p><p>After <code>using ReactiveKernelsJAX</code>, <code>jax_nuts_source(method)</code> emits the model with the transition. It reads the declared type of the data because it has no example of them. In Python call <code>step = bind_nuts(module, max_depth=3)</code> and pass the observations as <code>control</code> to <code>step</code>. The module differentiates with <code>jax.value_and_grad</code>. With a black box, supply the function to <code>bind_nuts</code> as <code>logdensity</code> or <code>value_and_gradient</code>.</p><h2 id="One-stochastic-transition" tabindex="-1">One stochastic transition <a class="header-anchor" href="#One-stochastic-transition" aria-label="Permalink to “One stochastic transition”">​</a></h2><p>Start at the origin of an eight-dimensional standard Gaussian. Use an identity diagonal inverse mass, step size <code>0.25</code>, maximum depth <code>10</code>, cached log density <code>0</code>, and cached zero gradient. Both runs use BlackJAX stopping. The native Julia draw uses <code>UInt64(731)</code> and JAX uses <code>jax.random.key(731)</code>. The backend generators produce different momenta and tree choices.</p><table tabindex="0"><thead><tr><th>Returned quantity</th><th>Julia</th><th>JAX</th></tr></thead><tbody><tr><td>Visited leaves</td><td><code>11</code></td><td><code>15</code></td></tr><tr><td>Attempted doublings</td><td><code>4</code></td><td><code>4</code></td></tr><tr><td>First two coordinates</td><td><code>[-0.9734987803, 0.3257740576]</code></td><td><code>[-0.08894943989, 0.2469893293]</code></td></tr><tr><td>Selected log density</td><td><code>-3.427039352</code></td><td><code>-0.2342080946</code></td></tr><tr><td>Mean acceptance statistic</td><td><code>0.9419440565</code></td><td><code>0.9879004573</code></td></tr><tr><td>Stop reason</td><td><code>U-turn</code></td><td><code>U-turn</code></td></tr></tbody></table><p>The Julia example counts its target calls.</p><table tabindex="0"><thead><tr><th>Returned quantity</th><th>Julia</th></tr></thead><tbody><tr><td>Visited leaves</td><td><code>11</code></td></tr><tr><td>Target calls</td><td><code>11</code></td></tr></tbody></table><p>To replay identical random choices across backends, construct the method with <code>nuts_randomness(:injected)</code> and supply the same momentum, directions and choice uniforms to each.</p><h2 id="Draws-from-a-chain&#39;s-stream" tabindex="-1">Draws from a chain&#39;s stream <a class="header-anchor" href="#Draws-from-a-chain&#39;s-stream" aria-label="Permalink to “Draws from a chain&#39;s stream”">​</a></h2><p>With <code>randomness=nuts_randomness(:stream)</code> the method draws its random numbers itself, with the draws of <a href="./../draws">Random draws</a>. Its caller gives the key of the chain, which is one integer, and the number of the transition:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">method </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> reactive_nuts_method</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; value_and_gradient, randomness</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">nuts_randomness</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:stream</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">state </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> reactive_nuts_state</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(method; chain_key</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">17</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, position, control, step_size, inverse_mass)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">run!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(state, method)   </span><span style="--shiki-light:#62687b;--shiki-dark:#818e99;"># transition 1</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">run!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(state, method)   </span><span style="--shiki-light:#62687b;--shiki-dark:#818e99;"># transition 2: the state counts</span></span></code></pre></div><p>One integer belongs to one chain. The chain&#39;s transitions count from 1, and its step-size search has the number 0. A number below 1 is refused, by compiled code too: under 0 a transition would repeat the momentum of the search. A chain is therefore the same whether it is made transition by transition, in one segment or in several, or one leapfrog step at a time:</p><table tabindex="0"><thead><tr><th style="text-align:left;">Method</th><th style="text-align:left;">It takes, in place of supplied numbers</th><th style="text-align:left;">It returns, to continue from</th></tr></thead><tbody><tr><td style="text-align:left;">one transition, <code>reactive_nuts_method</code></td><td style="text-align:left;"><code>chain_key</code>, <code>transition</code></td><td style="text-align:left;"><code>transition</code>, one higher</td></tr><tr><td style="text-align:left;">a segment, <code>nuts_segment_method</code></td><td style="text-align:left;"><code>chain_key</code>, <code>first_transition</code></td><td style="text-align:left;"><code>first_transition</code>, higher by <code>n_transitions</code></td></tr><tr><td style="text-align:left;">one leapfrog step, <code>nuts_advance_kernel</code></td><td style="text-align:left;"><code>chain_key</code>, <code>transition</code></td><td style="text-align:left;"><code>transition</code>, one higher when the tree is done</td></tr><tr><td style="text-align:left;">the step-size search, <code>nuts_step_size_search_method</code></td><td style="text-align:left;"><code>chain_key</code></td><td style="text-align:left;">the step size; it draws the same momentum for the same key</td></tr></tbody></table><p>What else draws under the same integer repeats the chain&#39;s keys, and no check can see it:</p><ul><li><p>Give every chain of a batch its own integer. Neighbours such as 17 and 18 will do.</p></li><li><p>A warm-up with <code>warmuphmc_randomness(:stream)</code> counts its transitions from 1 too. One whose step size nothing adapts, with a <code>stepsize_adaptation_limit</code> of 0 or 1, searches again after each restart, and each such search takes a number among those of the transitions. A segment that goes on from <code>warmuphmc_method</code> under the same integer starts behind them all, at <code>first_transition = read!(state, :transitions) + read!(state, :restarts) + 1</code>. At a limit of 2 or more this leaves one number unused for each restart, which costs nothing.</p></li><li><p><code>random_stream(17, t, 0)</code>, the stream of transition <code>t</code> of an HMC chain, has the key of transition <code>t</code> of the NUTS chain 17. Give the HMC chain another integer.</p></li></ul><p>A draw is named by the transition, by its purpose and by its place, so a draw that is not needed moves no other:</p><table tabindex="0"><thead><tr><th style="text-align:left;">Purpose</th><th style="text-align:left;">Draw</th><th style="text-align:left;">Place, counted from 0</th></tr></thead><tbody><tr><td style="text-align:left;">0</td><td style="text-align:left;">the standard normal numbers of the momentum</td><td style="text-align:left;">the coordinate</td></tr><tr><td style="text-align:left;">1</td><td style="text-align:left;">the direction of a doubling</td><td style="text-align:left;">the doubling</td></tr><tr><td style="text-align:left;">2</td><td style="text-align:left;">whether a new state becomes the proposal of its half, a stream for each doubling</td><td style="text-align:left;">the state&#39;s number in the half</td></tr><tr><td style="text-align:left;">3</td><td style="text-align:left;">whether the proposal of the half becomes that of the trajectory, a stream for each doubling</td><td style="text-align:left;">always 0</td></tr></tbody></table><p>The numbers are those of the same transition in a <a href="./warmup">warm-up</a> with <code>warmuphmc_randomness(:stream)</code>, where the kernels are printed. They differ from those of the default mode. Each draw has one definition for the interpreter, compiled Julia, JAX and C++, so one key gives the same chain on each, up to the rounding of each target&#39;s arithmetic.</p><p>In Python with JAX&#39;s 64-bit mode on, <code>bind_nuts</code> gives a step that takes the two integers. Giving the first transition number as an array avoids a second compilation when a Python integer becomes an array.</p><div class="language-python" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">python</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jax.jit(bind_nuts(module, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">logdensity</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">max_depth</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">draw </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> step(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">17</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, jnp.asarray(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">dtype</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">jnp.int64), position, value, gradient, step_size, inverse_mass)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">draw </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> step(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">17</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, draw[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;transition&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">], draw[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;position&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">], draw[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;logdensity&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">], draw[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;gradient&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">], step_size, inverse_mass)</span></span></code></pre></div><p>With 64-bit mode off, a <code>Float32</code> step takes one typed Threefry key. For a seed from 0 through <code>2**31 - 1</code>, <code>jax.random.key(seed, impl=&quot;threefry2x32&quot;)</code> starts the same chain as the integer in Julia. A key you have already split or folded starts its own chain.</p><div class="language-python" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">python</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">key </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jax.random.key(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">17</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">impl</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;threefry2x32&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">draw </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> step(key, jnp.int32(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), position, value, gradient, step_size, inverse_mass)</span></span></code></pre></div><p>For any 64-bit seed, keep both words with <code>jax.random.wrap_key_data(jnp.array([high, low], dtype=jnp.uint32), impl=&quot;threefry2x32&quot;)</code>, high word first. The step refuses a raw pair of words, a batch of keys, a key from another generator and, in this mode, an integer key.</p><p>The last transition in 32 bits is 2,147,483,646. It returns 2,147,483,647, and another step would overflow, so the program refuses it. A segment must leave room for its next number too. Check a wider integer before giving it to <code>jax.jit</code>, which can discard high bits before the step sees it.</p><h2 id="The-complete-examples" tabindex="-1">The complete examples <a class="header-anchor" href="#The-complete-examples" aria-label="Permalink to “The complete examples”">​</a></h2><p>From the package checkout, run the Julia script with <code>julia --project=. examples/samplers/nuts.jl</code>. The JAX script imports the tracked module from <code>generated/samplers/jax</code> and its support modules from <code>python</code>.</p><details class="kernel-full-source"><summary>Julia example</summary><a href="/ReactiveKernelMethods.jl/dev/files/examples/samplers/nuts.jl" download="nuts.jl">Download nuts.jl</a><pre tabindex="0" aria-label="nuts.jl"><code>using ReactiveKernelMethods, LinearAlgebra

joint(q, _) = (-dot(q, q) / 2, -q)
target = BlackBoxKernel(:eval; native=NativeBinding(joint),
    jax=JAXBinding(&quot;rkm_nuts&quot;, &quot;value_gradient&quot;))
method = reactive_nuts_method(; value_and_gradient=target, rule=:blackjax)
q = zeros(8)
prototypes = reactive_nuts_prototypes(method; position=q, logdensity=0.0,
    gradient=-q, inverse_mass=ones(8), step_size=0.25, max_depth=10,
    key=UInt64(731), control=())
inputs, outputs = nuts_inputs(method), nuts_outputs(method)
program = resolve_method(method; valid=inputs, outputs)
native = prepare_julia(program, prototypes; gradient=:eval)
destinations = map(outputs) do name
    x = prototypes[name]
    x isa AbstractArray ? similar(x) : nothing
end
calls = Ref(0)
function oracle!(gradient, q, control)
    calls[] += 1
    gradient .= .-q
    -dot(q,q)/2
end
args = Tuple(NamedTuple{inputs}(prototypes))
# The target is handed over as it is. Julia compiles the transition once for a
# workspace&#39;s types, whichever function it is handed; the image of an installed
# package holds it for this call.
result = NamedTuple{outputs}(transition!(native, destinations, oracle!; inputs=args))
@show result.position result.logdensity result.n_states result.depth result.turning result.diverged result.acceptance_rate calls[]
</code></pre></details><details class="kernel-full-source"><summary>JAX example</summary><a href="/ReactiveKernelMethods.jl/dev/files/examples/samplers/nuts.py" download="nuts.py">Download nuts.py</a><pre tabindex="0" aria-label="nuts.py"><code>import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import emitted  # noqa: F401  (import path for the emitted modules)
import jax
import jax.numpy as jnp
import nuts

def joint(q, control):
    return -jnp.dot(q, q) / 2, -q

compiled = nuts.bind(eval=joint)
q = jnp.zeros(8, dtype=jnp.float64)
args = nuts.pack_inputs(jax.random.key(731), q, 0.0, -q, 0.25, jnp.ones_like(q), (), 10, 1000.0)
out = dict(zip(compiled.OUTPUTS, jax.jit(compiled.transition)(*args)))
for name in (&quot;position&quot;, &quot;logdensity&quot;, &quot;n_states&quot;, &quot;depth&quot;, &quot;turning&quot;, &quot;diverged&quot;, &quot;acceptance_rate&quot;):
    print(name, out[name].tolist())
</code></pre></details>`,54)])}]]);export{a as __pageData,u as default};