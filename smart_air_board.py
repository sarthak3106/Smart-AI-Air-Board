import cv2
import mediapipe as mp
import numpy as np

# ---------------- SETUP ----------------

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)

mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(3,1280)
cap.set(4,720)

canvas=np.zeros((720,1280,3),np.uint8)

prev_x=0
prev_y=0

color=(255,0,255)
thickness=5


while True:

    success,frame=cap.read()

    if not success:
        break

    frame=cv2.flip(frame,1)

    h,w,_=frame.shape

    rgb=cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    result=hands.process(rgb)


    # ---------- TOOLBAR ----------

    cv2.rectangle(frame,(0,0),(160,80),(0,0,255),-1)
    cv2.rectangle(frame,(170,0),(330,80),(0,255,0),-1)
    cv2.rectangle(frame,(340,0),(500,80),(255,0,0),-1)
    cv2.rectangle(frame,(510,0),(670,80),(0,0,0),-1)
    cv2.rectangle(frame,(680,0),(860,80),(150,150,150),-1)

    cv2.putText(
        frame,"RED",
        (40,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        .8,(255,255,255),2
    )

    cv2.putText(
        frame,"GREEN",
        (190,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        .7,(255,255,255),2
    )

    cv2.putText(
        frame,"BLUE",
        (390,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        .8,(255,255,255),2
    )

    cv2.putText(
        frame,"ERASE",
        (540,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        .7,(255,255,255),2
    )

    cv2.putText(
        frame,"CLEAR",
        (710,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        .7,(0,0,0),2
    )



    # -------- HAND --------

    if result.multi_hand_landmarks:

        hand=result.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

        lm=hand.landmark


        x=int(lm[8].x*w)
        y=int(lm[8].y*h)

        curr_x=x
        curr_y=y


        cv2.circle(
            frame,
            (curr_x,curr_y),
            12,
            (255,255,255),
            -1
        )


        # finger states

        index_up = lm[8].y < lm[6].y
        middle_up = lm[12].y < lm[10].y


        # ===== SELECT MODE =====

        if index_up and middle_up:

            prev_x=0
            prev_y=0

            cv2.rectangle(
                frame,
                (curr_x-20,curr_y-20),
                (curr_x+20,curr_y+20),
                (0,255,255),
                3
            )

            if curr_y<80:

                if curr_x<160:

                    color=(0,0,255)
                    thickness=5

                elif curr_x<330:

                    color=(0,255,0)
                    thickness=5

                elif curr_x<500:

                    color=(255,0,0)
                    thickness=5

                elif curr_x<670:

                    color=(0,0,0)
                    thickness=40

                elif curr_x<860:

                    canvas=np.zeros(
                        (720,1280,3),
                        np.uint8
                    )


        # ===== DRAW MODE =====

        elif index_up and not middle_up:

            if prev_x==0:

                prev_x=curr_x
                prev_y=curr_y


            cv2.line(
                canvas,
                (prev_x,prev_y),
                (curr_x,curr_y),
                color,
                thickness
            )


            prev_x=curr_x
            prev_y=curr_y


        else:

            prev_x=0
            prev_y=0


    else:

        prev_x=0
        prev_y=0



    # ---------- MERGE ----------

    gray=cv2.cvtColor(
        canvas,
        cv2.COLOR_BGR2GRAY
    )

    _,mask=cv2.threshold(
        gray,
        20,
        255,
        cv2.THRESH_BINARY
    )

    mask_inv=cv2.bitwise_not(mask)

    frame_bg=cv2.bitwise_and(
        frame,
        frame,
        mask=mask_inv
    )

    canvas_fg=cv2.bitwise_and(
        canvas,
        canvas,
        mask=mask
    )

    final=cv2.add(
        frame_bg,
        canvas_fg
    )



    cv2.putText(
        final,
        "1 Finger = Draw | 2 Fingers = Select | Q=Exit",
        (20,700),
        cv2.FONT_HERSHEY_SIMPLEX,
        .8,
        (255,255,255),
        2
    )


    cv2.imshow(
        "Smart AI Air Board",
        final
    )



    if cv2.waitKey(1)&0xFF==ord('q'):
        break


cap.release()
cv2.destroyAllWindows()